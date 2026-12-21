"""Anonymized, synthetic trees only. Route identity must survive cross-branch sharing."""
from copy import deepcopy
import csv
import json
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import pytest

from tools.exporter import _index, export_bundle
from tools.flow_data import paths_at, segments, transitions
from tools.flow_svg import graphics, overview, route


def example(prefix=''):
    a, b = prefix+'a', prefix+'b'

    def mode(code, video, start, end, children=()):
        return dict(id=code, name='Local '+code, description='Original description of '+code, stages=list(children),
                    segments=[dict(video_id=video,start=start,end=end)])

    def stage(*modes):
        return dict(id='S'+modes[0]['id'],name='Stage '+modes[0]['id'],goal='Complete',modes=list(modes))

    children = [stage(mode(code,a,i,i+1)) for i,code in enumerate(('A','X','U','Z','C'))]
    task = dict(id='T1',name='Demo',description='Trajectory',video_ids=[a,b],stages=[
        stage(mode('parent',a,0,5,children), mode('B',b,0,1)),
        stage(mode('Y',b,1,3)),stage(mode('E',b,3,4))])
    # X and Z are two different visits to the same node. Y is in a shallower branch.
    # U has similar dynamics but represents another progress state.
    shared = dict(node_id='G1',dynamics_id='D1',name='Shared operation',description='Shared state change')
    mapping = {code:shared.copy() for code in ('X','Y','Z')}
    mapping['U'] = dict(shared,node_id='G2',name='Different progress')
    videos = [dict(id=v,name=v,duration=d,width=128,height=96) for v,d in ((a,5),(b,4))]
    return dict(name='Example',tasks=[task],videos=videos,global_review=dict(mapping=mapping))


def build(result):
    nodes, rows, *_ = _index(result, clips=True)
    items = segments(nodes, rows)
    paths = paths_at(items, len(result['videos']), max(p['depth'] for p in items))
    graph, routes = transitions(items, paths)
    return items, graph, routes


def test_global_nodes_preserve_passages_revisits_and_local_identity():
    result = example()
    original = deepcopy(result)
    items, graph, routes = build(result)
    assert result == original
    a, b = graph['paths']
    assert [[items[i]['code'] for i in path] for path in (a,b)] == [list('AXUZC'),list('BYE')]
    x, y, z = (items[i] for i in (a[1],b[1],a[3]))
    assert x['depth'] == 2 and y['depth'] == 1
    assert x['key'] == y['key'] == z['key']
    assert x['name'] == 'Shared operation' and x['tree_name'] == 'Local X'
    assert x['chain'] != z['chain'] and x['clip'] != z['clip'] and x['first'] != z['first']
    assert items[a[2]]['dynamics_id'] == x['dynamics_id'] and items[a[2]]['key'] != x['key']
    assert len(graph['nodes']) == 8  # 6 progress states, start and end
    node = graph['nodes'][x['key']]
    assert node['node_id'] == 'G1' and node['dynamics_id'] == 'D1'
    assert node['members'] == [0,1] and node['segments'] == [a[1],a[3],b[1]]
    assert [(r['video'],r['previous'],r['segment'],r['next']) for r in node['occurrences']] == [
        (0,a[0],a[1],a[2]), (0,a[2],a[3],a[4]), (1,b[0],b[1],b[2])]
    assert {(r['previous_key'],r['next_key']) for r in node['occurrences']} == {
        (items[p]['key'],items[q]['key']) for p,q in ((a[0],a[2]),(a[2],a[4]),(b[0],b[2]))}
    assert routes == [['start',*(items[i]['key'] for i in p),'end'] for p in (a,b)]
    for item in items:
        item['color'] = 0
    svg = ET.fromstring(graphics(*route(items,a,result['videos'][0])))
    assert [int(el.get('data-part')) for el in svg.findall('.//*[@data-part]')] == a
    total = ET.fromstring(graphics(*overview(items,graph,routes)))
    assert len(total.findall('.//*[@data-node]')) == 8
    assert all(word in ''.join(total.itertext()) for word in ('Shared operation','G1','D1'))


def test_consecutive_visits_have_separate_playback_and_observed_self_edges():
    result = example()
    mapping = result['global_review']['mapping']
    mapping['U'] = mapping['X'].copy()
    items, graph, routes = build(result)
    a = graph['paths'][0]
    loop, = [edge for edge in graph['edges'] if edge['source']==edge['target']]
    assert loop['members']==[0] and loop['occurrences']==[[a[1],a[2]],[a[2],a[3]]]
    assert len({items[i]['clip'] for i in a[1:4]})==3
    assert routes[0][2:5]==[loop['source']]*3
    for item in items:
        item['color'] = 0
    svg = ET.fromstring(graphics(*overview(items,graph,routes)))
    assert {int(el.get('data-edge')) for el in svg.findall('.//*[@data-edge]')} == set(range(len(graph['edges'])))


@pytest.mark.parametrize('stale', [False,True])
def test_stale_or_absent_mapping_keeps_tree_keys(stale):
    result = example()
    if stale:
        result['global_review']['stale'] = 'User edit'
    else:
        del result['global_review']
    items, graph, _ = build(result)
    assert all('node_id' not in p and p['name'] == 'Local '+p['code'] for p in items)
    assert len(graph['nodes']) == 10


def test_export_tables_report_refresh_and_stale_review(tmp_path,monkeypatch):
    from tools import refresh_flows
    result = example()
    sources = {v['id']:tmp_path/(v['id']+'.mp4') for v in result['videos']}
    export_bundle(result,tmp_path,sources)

    def read(name):
        return json.loads((tmp_path/name).read_text('utf-8'))

    assert read('global_review.json') == result['global_review']
    graph, = read('flow_manifest.json')['levels']
    with ZipFile(tmp_path/'flows.zip') as archive:
        assert json.loads(archive.read('flow_manifest.json'))['levels'] == [graph]
    assert len(graph['nodes']) == 8
    for file in ('segments.csv','modes.csv'):
        with (tmp_path/file).open(encoding='utf-8-sig',newline='') as source:
            rows = {r['Mode ID']:r for r in csv.DictReader(source)}
        assert len(rows) == 9 and rows['X']['Mode'] == 'Local X'
        assert rows['X']['Global node ID'] == rows['Y']['Global node ID'] == 'G1'
        assert rows['X']['Dynamics class ID'] == rows['U']['Dynamics class ID'] == 'D1'
    x, = [r for r in read('evidence.json') if r['mode_id']=='X']
    assert x['node_id']=='G1' and x['name']=='Shared operation'
    report = (tmp_path/'report.html').read_text('utf-8')
    data = json.loads(report.split('id="data">')[1].split('</script>')[0])
    assert data['paths'] == graph['paths'] and data['global_review']['count'] == 6
    assert 'global_review.json' in report
    monkeypatch.setattr(refresh_flows,'directory',lambda job:tmp_path)
    monkeypatch.setattr(refresh_flows,'lookup',lambda key:({},sources[key]))
    refresh_flows.rebuild(dict(clips=False))
    assert read('flow_manifest.json')['levels'] == [graph]
    result['global_review']['stale'] = 'Boundary changed'
    (tmp_path/'tsm.json').write_text(json.dumps(result),'utf-8')
    refresh_flows.rebuild(dict(clips=False))
    assert read('global_review.json')['stale'] == 'Boundary changed'
    assert len(read('flow_manifest.json')['levels'][0]['nodes']) == 10
    assert all('node_id' not in p for p in read('evidence.json'))
    assert 'Global node ID' not in (tmp_path/'segments.csv').read_text('utf-8-sig')


def test_pack_rebases_independent_runs_without_cross_linking():
    from tools.pack_flows import combine
    left, right = example('a'), example('b')
    combined = combine([left,right])
    items, graph, _ = build(combined)
    assert len(graph['nodes']) == 14
    x, y = [items[path[1]] for path in graph['paths'][::2]]
    assert x['node_id'] != y['node_id'] and x['dynamics_id'] != y['dynamics_id']
    assert graph['nodes'][x['key']]['members'] == [0,1]
    assert graph['nodes'][y['key']]['members'] == [2,3]
    assert left['global_review']['mapping']['X']['node_id']=='G1'
    right['global_review']['stale'] = True
    assert len(build(combine([left,right]))[1]['nodes']) == 16


def test_untrusted_identifiers_do_not_enter_svg_attributes_or_paths():
    result = example()
    bad = '"><script>alert(1)</script>'
    result['global_review']['mapping']['X'].update(node_id=bad,dynamics_id=bad,name=bad)
    items, graph, routes = build(result)
    for item in items:
        item['color'] = 0
        assert bad not in item['key'] and bad not in item['clip']
    svg = ET.fromstring(graphics(*overview(items,graph,routes)))
    assert not svg.findall('.//{*}script')
