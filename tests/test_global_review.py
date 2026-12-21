"""End-to-end global review with controlled replies and no cloud connection."""
import asyncio
from copy import deepcopy
from itertools import cycle
import json

import pytest

from agents.global_review import review_global
from core.config import CFG
from core.jobs import Stopped
from core.qwen_client import VisualLimitError, requests_left
from tools.exporter import _index
from tools.flow_data import paths_at, segments, transitions


def example(mixed=False):
    aliases = {'V1':'private-a','V2':'private-b'}
    if mixed:
        aliases.update(V3='private-c')
    captures = {}
    for v in aliases:
        events = [dict(start=i, end=i+1, before=f'{v} before {i}', after=f'{v} after {i}', action=f'{v} change {i}',
                       uncertain=False, filename='private') for i in range(3)]
        captures[v] = (dict(duration=3,events=events),
                       [(i/4,f'private-{v}-{i}.jpg') for i in range(12)])

    def mode(mid, v, a, b, *children):
        return dict(id=mid, name=mid, description='Effect', stages=list(children),
                    segments=[dict(video_id=aliases[v], start=a, end=b, evidence=[a])])

    def stage(*modes):
        return dict(id='S'+modes[0]['id'], name='Stage', goal='Observable condition', modes=list(modes))
    left = mode('P','V1',0,3,stage(mode('A','V1',0,1)),stage(mode('X','V1',1,2)),stage(mode('Z','V1',2,3)))
    right = mode('Q','V2',0,3,stage(mode('B','V2',0,1)),stage(mode('Y','V2',1,2)),stage(mode('C','V2',2,3)))
    tasks = [dict(id='T1', name='Task',description='State transition',video_ids=['private-a','private-b'],
                  stages=[stage(left,right)])]
    if mixed:
        tasks.append(dict(id='T2',name='Another task',description='New task',video_ids=['private-c'],
                          stages=[stage(mode('D','V3',0,1)),stage(mode('E','V3',1,3))]))
    result = dict(aliases=aliases, tasks=tasks, videos=[dict(id=v,name=v) for v in aliases.values()],
                  quality='standard', warnings=[])
    return result, captures


class Script:
    def __init__(self, groups, *, progress=None, dynamics=None, decisions=('confirm',), fault=None):
        self.groups = iter(groups)
        self.progress, self.dynamics = progress or {}, dynamics or {}
        self.decisions = cycle(decisions)
        self.fault = fault
        self.calls = []
        self.count = 0

    async def ask(self, role, data, frames=(), *, validate, **kwargs):
        assert requests_left(self) > 0
        self.count += 1
        self.calls.append((role, deepcopy(data), list(frames)))
        assert 'private' not in json.dumps(data)
        assert all('private' not in label for label,_ in frames)
        if self.fault:
            self.fault(role,data,frames)
        if role == 'mode_profile':
            assert frames
            reply = dict(profiles={mid:dict(progress_before='Before', progress_after='After',functional_goal='Change in conditions',
                prerequisites=[], effects=[], dynamics='Candidate search only', constraints=[],
                remaining_goals=[], uncertainty='') for mid in data['requested']})
        elif role == 'global_candidates':
            assert not frames
            reply = dict(summary='Global candidate search',groups=[dict(ids=ids,reason='Proposer rationale') for ids in next(self.groups)])
        elif role in ('dynamics_reviewer', 'progress_reviewer'):
            assert frames and len(frames)<=CFG['global_review_max_frames']
            assert 'Proposer rationale' not in str(data)
            if role=='dynamics_reviewer':
                assert set(data)=={'pairs','modes'}
            else:
                assert 'Independent dynamics verdict' not in str(data) and 'Candidate search only' not in str(data)
                assert data['paths'] and data['observations']
            checks = {}
            for k,pair in data['pairs'].items():
                evidence = [label.split()[0] for label,_ in frames if label.split()[2] in pair]
                if role=='dynamics_reviewer':
                    checks[k] = dict(decision=self.dynamics.get(pair,'same'),reason='Independent dynamics verdict',evidence=evidence)
                else:
                    votes = dict(entry='same',exit='same',context='same')
                    votes.update(self.progress.get(pair, {}))
                    checks[k] = dict(**votes,reason='Check progress at both endpoints.',evidence=evidence)
            reply = dict(checks=checks)
        elif role == 'global_check':
            assert frames and data['paths'].keys()==data['projected'].keys()
            reply = dict(checks={k:dict(decision=next(self.decisions),name='Shared process',description='Shared state',
                                        reason='Review the whole group.') for k in data['groups']})
        else:
            pytest.fail(role)
        validate(reply)
        return reply


def execute(model, *, mixed=False, sparse=False, video=False):
    result, captures = example(mixed)
    if sparse:
        captures['V1'][1][:] = [(0,'a'),(1,'b'),(2,'c')]
    before = deepcopy(result['tasks'])
    paths = {v:'private-video' if video else None for v in captures}
    asyncio.run(review_global(model,result,captures,paths,None,CFG['quality']['standard'],lambda *_:None))
    assert result['tasks'] == before
    return result


def test_global_identity_respects_confirmed_progress_cut_even_when_judges_agree():
    result,captures = example()
    result['split_review'] = dict(rounds=[dict(proposals=[
        dict(video='V1',applied=True,cuts=[1]),dict(video='V1',applied=False,cuts=[2])])])
    model = Script([[['A','X','Z']],[]])
    asyncio.run(review_global(model,result,captures,dict.fromkeys(captures),None,
                              CFG['quality']['standard'],lambda *_:None))
    projection = result['global_review']
    a,x = [projection['mapping'][mid] for mid in ('A','X')]
    assert a['node_id']!=x['node_id'] and a['dynamics_id']==x['dynamics_id']
    assert any('progress boundary' in row['status'] for row in projection['tasks'][0]['rounds'][0]['comparisons'])


def test_cross_branch_reentry_preserves_each_visit_and_shared_graph():
    model = Script([[['A','Y'],['Y','Z']],[]])
    result = execute(model)
    audit = result['global_review']
    report, = audit['tasks']
    assert report['possible_pairs'] == 28 and report['compared_pairs'] == 3
    assert len(report['profiles'])==8 and not result['warnings']
    assert {tuple(k) for k in model.calls[2][1]['pairs'].values()} == {('A','Y'),('Y','Z'),('A','Z')}
    assert [role for role,*_ in model.calls] == ['mode_profile','global_candidates','dynamics_reviewer',
                                               'progress_reviewer','global_check','global_candidates']
    mapping = audit['mapping']
    assert mapping['A'] == mapping['Y'] == mapping['Z']
    assert report['projected']['V1'][0] == report['projected']['V1'][-1]
    nodes,rows,*_ = _index(result,False)
    items = segments(nodes,rows)
    graph, _ = transitions(items,paths_at(items,2,2))
    shared = next(n for n in graph['nodes'].values() if n.get('node_id')==mapping['A']['node_id'])
    assert len(shared['occurrences'])==3
    assert [[items[i]['code'] for i in path] for path in graph['paths']] == [['A','X','Z'],['B','Y','C']]


@pytest.mark.parametrize('field',['entry','exit','context'])
def test_either_endpoint_or_context_veto_node_but_allow_type(field):
    model = Script([[['X','Y']],[]], progress={('X','Y'):{field:'different'}})
    result = execute(model)
    m = result['global_review']['mapping']
    assert m['X']['dynamics_id']==m['Y']['dynamics_id'] and m['X']['node_id']!=m['Y']['node_id']
    assert 'global_check' not in [c[0] for c in model.calls]


def test_different_dynamics_veto_and_no_unaudited_transitive_link():
    model = Script([[['A','Y'],['Y','Z']],[]],dynamics={('A','Z'):'different'})
    result = execute(model)
    m = result['global_review']['mapping']
    assert m['A'] == m['Y'] and m['Z']['dynamics_id'] != m['Y']['dynamics_id']


def test_mixed_task_scopes_and_no_cross_task_proposals():
    model = Script([[['A','D']], [['D','E']]])
    result = execute(model,mixed=True)
    one,two = result['global_review']['tasks']
    assert one['incomplete'] and one['before']==one['after']
    assert two['after']==1 and len(result['warnings']) == 1
    for role,data,frames in model.calls[2:]:
        assert 'V1' not in str(data) and 'V2' not in str(data)
        assert all('V3' in path for _,path in frames)


def test_final_pass_can_revoke_an_earlier_node_without_changing_intervals():
    model = Script([[['X','Y']],[['A','B']]], decisions=['confirm','confirm','confirm','confirm','reject'])
    result = execute(model)
    report, = result['global_review']['tasks']
    assert len(report['rounds']) == 3 and report['after']==7
    assert 'revoked' in report['rounds'][-1]['audit']
    assert len([1 for role,*_ in model.calls if role=='global_check']) == 3


def test_sparse_frames_do_not_authorize_sharing():
    result = execute(Script([[['X','Y']]]), sparse=True)
    report, = result['global_review']['tasks']
    assert report['after']==8 and report['dynamics_count']==8
    assert report['rounds'][0]['comparisons'][0]['dynamics']=='uncertain'


def test_only_uncertain_axis_reopens_and_uses_new_frames(monkeypatch):
    async def dense(path, folder, a, b, fps, width):
        return [(a+i/8, f'dense-{i}.jpg') for i in range(8)]
    monkeypatch.setattr('agents.dual_review.sample', dense)
    def clear(role,data,frames):
        if role=='progress_reviewer' and any('dense-' in p for _,p in frames):
            model.progress.clear()
    model = Script([[['X','Y']],[]],progress={('X','Y'):{'entry':'uncertain'}},fault=clear)
    result = execute(model,video=True)
    audit = result['global_review']['tasks'][0]['rounds'][0]['comparisons'][0]
    assert audit['initial']['progress_reviewer']['verdict']=='uncertain'
    assert audit['progress']=='same'
    assert {e['role'] for e in audit['dynamics_evidence']} == {'dynamics_reviewer'}
    assert {e['role'] for e in audit['progress_evidence']} == {'progress_reviewer'}
    assert [role for role,*_ in model.calls].count('dynamics_reviewer')==1


def test_dense_retry_requires_new_visible_timestamps_even_after_resizing(monkeypatch):
    async def dense(path, folder, a, b, fps, width):
        # New files and interior frames, but the two-frame budget only admits old endpoints.
        return [(a+i/8, f'dense-{i}.jpg') for i in range(7)]
    monkeypatch.setattr('agents.dual_review.sample', dense)
    monkeypatch.setitem(CFG,'global_review_max_frames',4)
    model = Script([[['X','Y']],[]],progress={('X','Y'):{'exit':'uncertain'}})
    result = execute(model,video=True)
    assert [role for role,*_ in model.calls].count('progress_reviewer')==1
    assert result['global_review']['tasks'][0]['after']==8


def test_visual_rejection_resizes_without_dropping_members():
    def reject(role, data, frames):
        if role=='progress_reviewer' and len(frames)>4:
            raise VisualLimitError('Request exceeds the size limit.', local=True)
    model = Script([[['X','Y']],[]],fault=reject)
    result = execute(model)
    assert [len(images) for role,_,images in model.calls if role=='progress_reviewer']==[8,4]
    assert not result['warnings'] and result['global_review']['tasks'][0]['after']==7


def test_budget_does_not_approve_missing_pairs(monkeypatch):
    monkeypatch.setitem(CFG,'max_requests',5)
    monkeypatch.setitem(CFG,'global_review_max_frames',4)
    result = execute(Script([[['X','Y','Z']]]))
    report, = result['global_review']['tasks']
    assert report['incomplete'] and report['after']==7 and report['compared_pairs']==1
    assert result['warnings']


@pytest.mark.parametrize('limit', [5,6,7])
def test_do_not_open_unaffordable_second_round(monkeypatch,limit):
    monkeypatch.setitem(CFG,'max_requests',limit)
    model = Script([[['X','Y']]],progress={('X','Y'):{'context':'different'}})
    # The first round keeps the two nodes separate and shares only the mechanism.
    result = execute(model)
    audit, = result['global_review']['tasks']
    assert len(audit['rounds'])==1 and not result['warnings']
    assert 'another round' in audit['stop']
    assert [r for r,*_ in model.calls].count('global_candidates')==1
    assert audit['compared_pairs']==1 and audit['after']==8


@pytest.mark.parametrize('limit', [5,6])
def test_countercheck_with_last_request_or_stop_after_completed_round(monkeypatch,limit):
    monkeypatch.setitem(CFG,'max_requests',limit)
    model = Script([[['X','Y']]],decisions=['confirm','reject'])
    result = execute(model)
    audit, = result['global_review']['tasks']
    assert not result['warnings'] and len(model.calls)==limit
    assert [r for r,*_ in model.calls].count('global_candidates')==1
    assert audit['after']==(7 if limit==5 else 8)


@pytest.mark.parametrize('failed_role',['dynamics_reviewer','progress_reviewer','global_check'])
def test_incomplete_batch_never_approves_and_stop_propagates(failed_role):
    def fault(role, *args):
        if role==failed_role:
            raise ConnectionError('Simulated connection failure')
    result = execute(Script([[['A','Y']]],fault=fault))
    report, = result['global_review']['tasks']
    assert report['incomplete'] and report['before']==report['after']==report['dynamics_count']
    def stop(*a):
        raise Stopped()
    with pytest.raises(Stopped):
        execute(Script([],fault=stop))
