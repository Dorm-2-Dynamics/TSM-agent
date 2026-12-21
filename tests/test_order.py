"""Event-only structure decisions and partial recovery. No cloud or input videos."""
import asyncio
from copy import deepcopy
from types import SimpleNamespace

import pytest
from agents.hierarchy import expand, ordered, rebuild, OLD_WARNING
from agents.orchestrator import analyze
from agents.sequence import stage_index
from core.tree import move_boundary, walk
from tools.exporter import _index
from tools.flow_data import segments, paths_at


def trace(cuts):
    return [dict(action=f'Action {i}',before='Before',after='After',start=a,end=b,uncertain=False)
            for i,(a,b) in enumerate(zip([0,*cuts],cuts),1)]


def step(name, **through):
    return dict(name=name,goal=name,through=through)


def split(*steps):
    return dict(decision='split',reason='The subgoals are independently observable.',stages=list(steps))


def primary(mode,events):
    return dict(id=mode,name=mode,description=mode,segments=[
        dict(video_id=v,start=0,end=es[-1]['end'],evidence=[],uncertain=False) for v,es in events.items()],stages=[])


def assert_no_clocks(obj):
    if isinstance(obj,dict):
        assert obj.keys().isdisjoint({'start','end','duration','ends','fps','path','filename'})
        for x in obj.values():
            assert_no_clocks(x)
    elif isinstance(obj,list):
        for x in obj:
            assert_no_clocks(x)


def test_time_warp_has_no_effect_on_semantic_input_or_route():
    # Both recordings contain three actions. Timing and idle time vary independently.
    def run(first,second):
        requests=[]
        async def ask(role,data,frames=(),*,validate=None,**kw):
            if role in ('stage','mode','substage','submode'):
                assert_no_clocks(data)
                assert all(label.split()[1].startswith('E') for label,_ in frames)
                requests.append((role,data,[label for label,_ in frames]))
            if role=='verifier':
                assert set(data)=={'observations','feedback','stages','modes','children','limit'}
            group=[dict(name='Shared strategy',description='Identical sequence',ids=['V1','V2'])]
            answer={
                'stage':{'tasks':[dict(name='Task',description='Move',stages=[
                    dict(name='First step',goal='Complete',through=dict(V1='E2',V2='E2')),
                    dict(name='Second step',goal='Reset',through=dict(V1='E3',V2='E3'))])]},
                'mode':{'groups':{'S1':group,'S2':group}},
                'substage':split(step('Left',V1='E1',V2='E1'),step('Right',V1='E2',V2='E2')),
                'submode':{'groups':{k:[dict(group[0],name=label)] for k,label in [('S1','Left'),('S2','Right')]}},
                'verifier':dict(reviews=[],revision='',warnings=[]),
                'labels':{'fixes':[]}
            }[role]
            if validate:
                validate(answer)
            return answer
        pool={}
        videos=[]
        for key,cuts in [('a',first),('b',second)]:
            videos.append(dict(id=key,duration=cuts[-1]))
            es=trace(cuts)
            pool[key]=(dict(events=es,duration=cuts[-1]),[(e['start'],'frame') for e in es])
        result=asyncio.run(analyze(SimpleNamespace(ask=ask,usage={}),dict(a=None,b=None),videos,
                   dict(id='job',strategy='full',quality='standard',name='Example'),lambda *a:None,subset=pool))
        assert not result['warnings']
        for v,cuts in zip(['a','b'],[first,second]):
            pieces=[(m['name'],seg['start'],seg['end']) for s,m,seg in walk(result['tasks'][0]['stages'])
                    if seg['video_id']==v and s['id'].startswith('Sub')]
            assert pieces==[('Left',0,cuts[0]),('Right',cuts[0],cuts[1])]
        assert [r[0] for r in requests]==['stage','mode','substage','submode']
        return requests
    assert run([1,2,3],[2,4,5])==run([.5,19,20],[10,11,100])


def test_broken_video_retains_parent_and_can_edit_boundary():
    events={'V1':trace([1,3,4]),'V2':trace([5,8,10])}
    a,b=[primary(key,events) for key in ['M1','M2']]
    for seg in a['segments']:
        seg['end']=events[seg['video_id']][1]['end']
    for seg in b['segments']:
        seg['start']=events[seg['video_id']][1]['end']
    tasks=[dict(id='T1',name='Task',video_ids=list(events),stages=[
        dict(id='S1',name='Operation',modes=[a]),dict(id='S2',name='Return to start',modes=[b])])]
    async def ask(role,data,**kwargs):
        assert role=='substage' and data['parent']['id']=='M1'
        return split(step('Left',V1='E1',V2='E99'),step('Right',V1='E2',V2='E2'))
    _,notes,records=asyncio.run(expand(SimpleNamespace(ask=ask),tasks,events,{v:[] for v in events},think=False))
    assert list(records[0]['retained'])==['V2']
    assert len(notes)==1 and 'V2' in notes[0] and 'E99' in notes[0] and 'M1' in notes[0]
    assert len(a['stages'])==2
    move_boundary(tasks,'V2','S1',9)
    assert b['segments'][1]['start']==9 and a['segments'][1]['end']==9
    nodes,rows,*_=_index(dict(tasks=tasks,videos=[dict(id=v,name=v) for v in events]),False)
    items=segments(nodes,rows)
    ids=paths_at(items,2,2)
    assert [[items[i]['code'] for i in path] for path in ids]==[['SubM1','SubM2','M2'],['M1','M2']]


@pytest.mark.parametrize('recovers',[True,False])
def test_failure_never_rewrites_good_sibling(recovers):
    events={'V1':trace([1,2]),'V2':trace([3,4])}
    a,b=[primary('M'+v[1:],{v:e}) for v,e in events.items()]
    calls=[]
    async def ask(role,data,**kwargs):
        calls.append(data['parent']['id'])
        if calls[-1]=='M1':
            return split(step('A',V1='E1'),step('B',V1='E2'))
        assert list(data['observations'])==['V2']
        if not recovers:
            raise ConnectionError('Simulated retry failure')
        return split(step('C',V2='E1'),step('D',V2='E2'))
    out,issues,_=asyncio.run(expand(SimpleNamespace(ask=ask),[dict(stages=[dict(id='S1',modes=[a,b])])],
                           events,{v:[] for v in events},think=True))
    assert calls==['M1','M2']
    assert len(a['stages'])==2 and a['stages'][0]['name']=='A'
    assert ('M2' in out)==recovers and bool(issues)!=recovers


def test_duplicate_member_and_broken_grandchild_are_isolated():
    events = dict(V1=trace([1,2,3]),V2=trace([1,2,3]))
    mode = primary('M1',events)
    async def ask(role,data,validate,**kwargs):
        if data['depth']==3:
            return split(step('C',V1='E1'))
        if role=='substage':
            return split(step('A',V1='E2',V2='E1'),step('B',V1='E3',V2='E3'))
        group = dict(name='Shared',description='Identical',ids=['V1','V2'])
        with pytest.raises(ValueError,match='Group members'):
            validate(dict(groups=dict(S1=[group,group],S2=[group])))
        return dict(groups=dict(S1=[group],S2=[group]))
    tasks=[dict(stages=[dict(id='S1',modes=[mode])])]
    timed,notes,records=asyncio.run(expand(SimpleNamespace(ask=ask),tasks,events,dict(V1=[],V2=[]),think=False))
    assert len(notes)==2 and len(timed['M1'])==2
    assert [r['decision'] for r in records]==['split','stop','stop']
    assert all(s['modes'][0]['stages']==[] for s in mode['stages'])


def test_bad_clock_is_isolated_even_when_semantic_paths_are_identical():
    events = dict(V1=trace([1,3]),V2=trace([2,5]))
    mode = primary('M1',events)
    plan = [step('Pick',V1='E1',V2='E1'),step('Place',V1='E2',V2='E2')]
    async def ask(*args,**kwargs):
        return split(*plan)
    events['V2'][0]['end'] = 7
    tasks=[dict(stages=[dict(id='S1',modes=[mode])])]
    timed,notes,_=asyncio.run(expand(SimpleNamespace(ask=ask),tasks,events,dict(V1=[],V2=[]),think=False))
    assert 'V2' in notes[0] and 'M1' in notes[0]
    assert [s['ends'] for s in timed['M1']]==[{'V1':1},{'V1':3}]
    assert len(mode['segments'])==2


def test_rebuild_keeps_previous_revision_on_invalid_reply():
    ev={'a':trace([1,3])}
    result=dict(videos=[dict(id='a')],events=ev,warnings=[OLD_WARNING],
                tasks=[dict(stages=[dict(id='S1',modes=[primary('M1',ev)])])])
    before=deepcopy(result)
    async def ask(*a,**kw):
        raise ValueError('Substage response validation failed. Invalid stages. Try again.')
    with pytest.raises(ValueError,match='Invalid stages'):
        asyncio.run(rebuild(SimpleNamespace(ask=ask),result,{'a':[0,1]},False))
    assert result==before


@pytest.mark.parametrize('bad',['E0','E4','E2',3.0,'2.5',None])
def test_primary_requires_ordered_event_references(bad):
    proposal={'tasks':[dict(name='Task',description='Task',stages=[
        dict(name='A',goal='A',through={'V1':'E2'}),dict(name='B',goal='B',through={'V1':bad})])]}
    with pytest.raises(ValueError):
        stage_index(proposal,ordered({'V1':trace([1,2,3])}))
