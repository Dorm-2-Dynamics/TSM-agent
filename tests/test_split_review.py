"""Offline end-to-end tests of the event-internal review, including rollback."""
import asyncio
from collections import defaultdict
from pathlib import Path

import pytest

from agents import sampling
from agents.orchestrator import analyze
from agents.sequence import pictures
from core import config
from core.jobs import Stopped
from core.qwen_client import InvalidReply, VisualLimitError, requests_left


class Scenario:
    def __init__(self, mixed=False, fault='', repeat=False):
        self.mixed, self.fault, self.repeat = mixed, fault, repeat
        self.count = 0
        self.usage = {}
        self.roles = []
        self.calls = defaultdict(list)

    async def ask(self, role, data, frames=(), *, validate, **kwargs):
        assert requests_left(self) > 0
        self.count += 1
        self.roles.append(role)
        self.calls[role].append(data)
        assert 'private' not in str(data)
        assert all('private' not in label and path.is_file() for label,path in frames)
        if role == 'observer':
            answer = dict(task='Continuous',events=[dict(start=0,end=6,before='Initial state',after='Final state',
                                                  action='Continuous change',uncertain=False)])
        elif role == 'event_review':
            answer = dict(trajectories={v:dict(reason='The original events cover the full trajectory.',edits=[]) for v in data['trajectories']})
            if self.fault == 'missing':
                answer['trajectories'].pop('V2')
                raise InvalidReply('Missing ID',answer)
        elif role == 'stage':
            obs = data['observations']
            if 'required' in data and self.fault == 'rollback':
                raise InvalidReply('Invalid rebuild')
            if 'required' in data and self.fault == 'discard':
                answer = dict(tasks=[dict(name='Task',description='Error',stages=[
                    dict(name='Process',goal='Endpoint',through={v:list(obs[v])[-1] for v in obs})])])
            else:
                groups = [['V1','V2'],['V3','V4']] if self.mixed and len(obs)==4 else [list(obs)]
                answer = dict(tasks=[])
                for group in groups:
                    stages = []
                    for i in range(max(len(obs[v]) for v in group)):
                        through = {v:list(obs[v])[i] for v in group if i<len(obs[v])}
                        stages.append(dict(name='Progress',goal='Result',through=through))
                    answer['tasks'].append(dict(name='Task',description='Process',stages=stages))
        elif role == 'mode':
            answer = dict(groups={k:[dict(name='Process',description='Effect',ids=list(s['spans']))]
                                  for k,s in data['stages'].items()})
        elif role == 'verifier':
            warnings = ['Check progress within the event.'] if len(self.calls[role])==1 and not self.mixed else []
            answer = dict(reviews=[],warnings=warnings,revision='')
        elif role == 'split_review':
            assert len(frames) <= config.CFG['split_review_max_frames']
            by_event = defaultdict(list)
            for label, path in frames:
                f,v,e,m = label.split()
                assert m in data['paths'][v]
                by_event[v,e].append(f)
            if self.fault == 'size' and len(self.calls[role])==1:
                raise VisualLimitError('Request too large',local=True)
            proposals = []
            for v,events in data['observations'].items():
                if self.mixed and v in ('V1','V2'):
                    continue
                if len(events)==1 or (self.repeat and len(events)==2):
                    e = list(events)[-1]
                    refs = by_event[v,e]
                    anchor = refs[len(refs)//2]
                    if self.fault == 'foreign':
                        anchor = by_event['V2',e][0]
                    anchors = [refs[len(refs)//3],refs[2*len(refs)//3]] if self.fault=='multiple' else [anchor]
                    proposals.append(dict(video=v,event=e,anchors=anchors,reason='Proposer-only rationale'))
            answer = dict(summary='Check every trajectory.',proposals=proposals)
        elif role == 'split_check':
            assert 'Proposer-only rationale' not in str(data) and 'feedback' not in data
            assert len(frames)<=config.CFG['split_review_max_frames']
            if self.fault == 'stop':
                raise Stopped()
            if self.fault == 'late' and len(self.calls[role])>1:
                raise ConnectionError('A later batch failed.')
            if self.fault == 'size' and len(self.calls[role])==1:
                raise VisualLimitError('Review request too large',local=True)
            checks = {}
            for key,item in data['items'].items():
                local = item['local']
                pos = len(local)//2
                if len(local)>5:
                    pos += int(item['video'][1:])%2
                cut = local[pos]
                if self.fault=='keep':
                    checks[key] = dict(decision='keep', reason='Only the movement is continuous.', cuts=[], parts=[])
                    continue
                checks[key] = dict(decision='split', reason='A prerequisite is now satisfied.',cuts=[cut],parts=[
                    dict(action='Establish',after='Intermediate condition',evidence=[item['frames'][0]]),
                    dict(action='Complete',after='End',evidence=[cut])])
                if self.fault=='multiple':
                    assert item['max_cuts']==2
                    cuts = [local[len(local)//4],local[3*len(local)//4]]
                    checks[key].update(cuts=cuts,parts=[
                        dict(action='Change',after=f'Condition {i}',evidence=[f])
                        for i,f in enumerate([item['frames'][0],*cuts])])
                if self.fault=='wrong_evidence' and item['video']=='V1':
                    checks[key]['parts'][0]['evidence'] = [cut]
            answer = dict(checks=checks)
            if self.fault=='wrong_evidence':
                with pytest.raises(ValueError, match='evidence from that segment'):
                    validate(answer)
                raise InvalidReply('Invalid evidence',answer)
        else:
            pytest.fail(f'Unexpected call to {role}')
        validate(answer)
        return answer


@pytest.fixture
def run(monkeypatch,tmp_path):
    monkeypatch.setattr(config,'DATA',tmp_path)
    monkeypatch.setitem(config.CFG,'global_review_rounds',0)
    def samples(path, folder, start, end, fps, width):
        result = []
        for n in range(round(6*fps)):
            t = n/fps
            if start <= t < end:
                file = folder/f'{path.stem}-{t}.jpg'
                file.write_bytes(b'fixture')
                result.append((t,file))
        return result
    monkeypatch.setattr(sampling,'sample_frames',samples)
    def execute(model,n=1):
        videos = [dict(id=f'private{i+1}',duration=6) for i in range(n)]
        paths = {v['id']:Path(v['id']+'.mp4') for v in videos}
        job = dict(id='test', name='test', strategy='full', quality='standard', max_depth=1)
        result = asyncio.run(analyze(model, paths, videos, job, lambda *_:None))
        assert not list(tmp_path.glob('frames-*'))
        return result
    return execute


@pytest.mark.parametrize('n',[1,8])
def test_reopen_singleton_per_video_evidence_and_rebuild(run,n):
    model = Scenario()
    result = run(model,n)
    report = result['split_review']
    assert (report['before'],report['after']) == (n,2*n)
    first, last = report['rounds']
    assert first['frames']==12*n and first['check_frames'] > first['frames'] and not last['proposals']
    assert len({p['cuts'][0] for p in first['proposals']})==min(2,n)
    assert model.roles.count('observer')==n and model.roles.count('event_review')==int(n>1)
    assert model.roles.count('verifier')==model.roles.count('stage')==model.roles.count('mode')==2
    assert model.roles.count('split_check')==1 and 'mode_review' not in model.roles
    assert 'Check progress within the event.' in first['original_warnings']
    assert not result['warnings'] and 'independently verified' in result['mode_review']['tasks'][0]['stop']
    for p in first['proposals']:
        assert p['applied'] and len(p['evidence'])==2
        assert all(r['video']==p['video'] for r in p['evidence'])
        a,b = result['events'][result['aliases'][p['video']]]
        assert (a['start'],b['end'],a['before'],b['after'])==(0,6,'Initial state','Final state')
        assert a['after']==b['before']=='Intermediate condition'
        assert a['end']==b['start']==p['cuts'][0]
    assert len(result['tasks'][0]['stages'])==2


@pytest.mark.parametrize('fault',['rollback','discard','foreign','keep'])
def test_no_partial_commit_of_invalid_or_vetoed_split(run,fault):
    result = run(Scenario(fault=fault),2)
    report = result['split_review']
    assert report['before']==report['after']==2
    assert all(len(events)==1 for events in result['events'].values())
    assert len(result['tasks'][0]['stages'])==1
    assert not any(p['applied'] for row in report['rounds'] for p in row['proposals'])
    assert bool(report['warnings'])==(fault!='keep')


def test_mixed_rebuild_one_task_preserves_other_aliases_and_tree_ids(run):
    model = Scenario(mixed=True)
    result = run(model,4)
    assert [len(t['stages']) for t in result['tasks']]==[1,2]
    assert set(model.calls['stage'][-1]['observations'])=={'V3','V4'}
    assert [set(x['paths']) for x in model.calls['split_review']]==[{'V1','V2'},{'V3','V4'},{'V3','V4'}]
    assert {r['mode_id'] for r in result['recursion']}=={'T1M1','T2M1','T2M2'}
    assert [len(result['events'][v]) for v in result['aliases'].values()]==[1,1,2,2]


def test_second_round_keeps_first_cut_and_stops_at_limit(run):
    model=Scenario(repeat=True)
    result=run(model)
    assert len(result['events']['private1'])==3
    assert model.calls['stage'][-1]['required']=={'V1':['E1','E2']}
    assert 'round limit' in result['split_review']['stop']


def test_multiple_boundaries_in_one_event(run):
    model = Scenario(fault='multiple')
    result = run(model)
    a,b,c = result['events']['private1']
    assert a['end']==b['start'] < b['end']==c['start']
    assert a['after']==b['before'] and b['after']==c['before']
    assert model.calls['stage'][-1]['required']=={'V1':['E1','E2']}
    assert len(result['tasks'][0]['stages'])==3


def test_first_pass_can_rebuild_at_exact_budget(run,monkeypatch):
    monkeypatch.setitem(config.CFG,'max_requests',11)
    model = Scenario()
    result = run(model)
    assert model.count==9
    assert result['split_review']['after']==2
    assert result['split_review']['rounds'][0]['proposals'][0]['applied']
    assert any('Insufficient requests' in w for w in result['warnings'])


@pytest.mark.parametrize('fault',['late','wrong_evidence','missing','size'])
def test_independent_batches_and_replies(run,monkeypatch,fault):
    if fault=='late':
        monkeypatch.setitem(config.CFG,'split_review_max_frames',16)
    model = Scenario(fault=fault)
    result = run(model,2)
    if fault=='missing':
        assert any('V2' in w for w in result['warnings']) and result['event_review']['trajectories']['V2']['fallback']
    if fault in ('late','wrong_evidence'):
        assert sorted(map(len,result['events'].values()))==[1,2]
        assert result['split_review']['warnings']
    else:
        assert result['split_review']['after']==4


def test_budget_preserves_valid_tree(run,monkeypatch):
    monkeypatch.setitem(config.CFG,'max_requests',7)
    model = Scenario()
    result = run(model)
    assert model.count==5 and result['split_review']['before']==result['split_review']['after']==1
    assert any('Insufficient requests' in w for w in result['warnings'])


def test_cancellation_propagates(run):
    with pytest.raises(Stopped):
        run(Scenario(fault='stop'))


def test_spare_frames_inside_event_respect_branch_scope():
    frames = [(i/4,i) for i in range(40)]
    events=[dict(start=0,end=5),dict(start=5,end=10)]
    images=pictures('V1',frames,events,10,keys=['E2'])
    assert len(images)==10 and images[0][1]==20 and images[-1][1]==39
    assert all(label=='V1 E2' and i>=20 for label,i in images)
