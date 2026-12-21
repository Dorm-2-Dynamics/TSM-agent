"""Exercise the depth controller with deterministic responses and no network."""
import asyncio
from types import SimpleNamespace

import pytest

from agents.hierarchy import expand
from agents.orchestrator import analyze, separate
from core.config import CFG
from core import config
from core.jobs import Stopped
from tools.exporter import _index
from tools.flow_data import segments, paths_at


def source(n):
    return [dict(start=i,end=i+1,action=f'Action {i+1}',after=f'State {i+1}') for i in range(n)]


def peel(data):
    keys = data['parent']['events']
    return dict(decision='split',reason='An intermediate goal has been reached.',stages=[
        dict(name='Complete the first step',goal='Finish the current operation.',through={v:k[0] for v,k in keys.items()}),
        dict(name='Continue',goal='Finish the remaining steps.',through={v:k[-1] for v,k in keys.items()})])


def one_mode(data):
    return dict(groups={sid:[dict(name='Same sequence',description='Keep the same order.',ids=list(s['spans']))]
                         for sid,s in data['stages'].items()})


def tree(events, groups):
    modes = [dict(id=f'M{i}',name='Operation',description='Continuous operation',stages=[],
                  segments=[dict(video_id=v,start=0,end=len(events[v]),uncertain=False) for v in members])
             for i,members in enumerate(groups,1)]
    return [dict(id='T1',name='Test',video_ids=list(events),stages=[dict(id='S1',name='Execute',modes=modes)])]


def test_parallel_jobs_have_independent_caps_and_nested_event_windows():
    async def run(limit):
        events = {v:source(18) for v in ['V1','V2']}
        tasks = tree(events,[list(events)])
        calls = []
        async def ask(role,data,**kw):
            await asyncio.sleep(0)
            d = data['depth']
            calls.append((d,role))
            assert len(data['ancestors'])==d-2
            assert list(data['observations']['V1'])==[f'E{i}' for i in range(d-1,19)]
            assert data['parent']['events']['V2']==list(data['observations']['V2'])
            reply = peel(data) if role=='substage' else one_mode(data)
            kw['validate'](reply)
            return reply
        timed,notes,records = await expand(SimpleNamespace(ask=ask),tasks,events,dict(V1=[],V2=[]),
                                           think=True,max_depth=limit)
        expected = limit or 8
        assert calls==[(d,r) for d in range(2,expected+1) for r in ('substage','submode')]
        assert not notes and max(r['depth'] for r in records)==expected
        assert len(set(r['mode_id'] for r in records))==len(records)==2*expected-1
        assert all(r['depth']==len(r['path']) and r['mode_id']==r['path'][-1] for r in records)
        assert 'maximum depth' in records[-1]['reason']
        nested = timed.get('M1',[])
        for d in range(2,expected+1):
            left,right = nested
            assert left['ends']==dict(V1=d-1,V2=d-1)
            assert right['ends']==dict(V1=18,V2=18)
            nested = right['modes'][0]['stages']
        assert not nested
        nodes,rows,*_ = _index(dict(tasks=tasks,videos=[dict(id=v,name=v) for v in events]),True)
        items = segments(nodes,rows)
        for path in paths_at(items,2,expected):
            assert [(items[i]['start'],items[i]['end']) for i in path]==[
                *((j,j+1) for j in range(expected-1)),(expected-1,18)]
    async def main():
        await asyncio.gather(*(run(n) for n in (None,1,2,8,16)))
    asyncio.run(main())
    assert CFG['max_depth']==8


def test_partial_coverage_keeps_shorter_path_and_original_ids():
    events = {v:source(n) for v,n in [('V1',1),('V2',3),('V3',4)]}
    tasks = tree(events,[list(events)])
    async def ask(role,data,**kw):
        assert set(data['observations'])=={'V2','V3'}
        if data['depth']==3:
            return dict(decision='stop',reason='Only fine adjustments remain.',stages=[])
        if role=='submode':
            return one_mode(data)
        return peel(data)
    _,notes,records = asyncio.run(expand(SimpleNamespace(ask=ask),tasks,events,
                                         dict.fromkeys(events,[]),think=False))
    assert not notes and records[0]['retained']=={'V1':'Fewer than two events'}
    assert records[-1]['reason']=='Only fine adjustments remain.'
    nodes,rows,*_ = _index(dict(tasks=tasks,videos=[dict(id=v,name=v) for v in events]),False)
    items = segments(nodes,rows)
    assert [len(p) for p in paths_at(items,3,8)]==[1,2,2]


def test_budget_keeps_valid_tree_and_reserves_verification(monkeypatch,tmp_path):
    monkeypatch.setattr(config,'DATA',tmp_path)
    monkeypatch.setitem(CFG,'max_requests',6)
    events = source(5)
    calls = []
    model = SimpleNamespace(count=0,usage={})
    async def ask(role,data,*args,**kw):
        model.count += 1
        calls.append(role)
        if role=='stage':
            return dict(tasks=[dict(name='Task',description='Overall task',stages=[
                dict(name='Stage',goal='Complete',through={'V1':'E5','V2':'E5'})])])
        if role in ('mode','submode'):
            return one_mode(data)
        if role=='substage':
            return peel(data)
        if role=='verifier':
            assert len(data['children']['M1'])==2
            return dict(reviews=[],warnings=[],revision='More evidence is needed.')
        assert role=='labels'
        return dict(fixes=[])
    model.ask = ask
    videos = [dict(id=v,duration=5) for v in ['a','b']]
    result = asyncio.run(analyze(model,dict(a=None,b=None),videos,
        dict(strategy='full',quality='standard',name='Request budget',id='a'),lambda *_:None,
        subset={v:(dict(events=events),[]) for v in ('a','b')}))
    assert calls==['stage','mode','substage','submode','verifier','labels']
    assert result['recursion'][-1]['source']=='budget'
    assert len(result['tasks'][0]['stages'][0]['modes'][0]['stages'])==2
    assert any('requests' in w for w in result['warnings'])


def test_same_level_order_and_barrier(monkeypatch):
    monkeypatch.setitem(CFG,'max_concurrency',2)
    events = {f'V{i}':source(3) for i in range(1,6)}
    tasks = tree(events,[[v] for v in events])
    running = peak = completed = 0
    async def ask(role,data,**kw):
        nonlocal running,peak,completed
        running += 1
        peak = max(peak,running)
        if data['depth']==2:
            await asyncio.sleep(.01 if data['parent']['id']=='M1' else 0)
            completed += 1
        else:
            assert completed==5
        running -= 1
        return peel(data)
    _,_,records = asyncio.run(expand(SimpleNamespace(ask=ask),tasks,events,dict.fromkeys(events,[]),think=False))
    assert peak==2
    assert [r['mode_id'] for r in records if r['depth']==2]==[f'SubM{i}' for i in range(1,11)]
    assert [r['path'][0] for r in records if r['depth']==2]==[f'M{i}' for i in range(1,6) for _ in range(2)]


def test_stop_cancels_inflight_sibling():
    events = {v:source(2) for v in ['V1','V2']}
    tasks = tree(events,[['V1'],['V2']])
    drained = []
    async def ask(role,data,**kw):
        if data['parent']['id']=='M1':
            await asyncio.sleep(0)
            raise Stopped()
        try:
            await asyncio.sleep(30)
        finally:
            drained.append(True)
    with pytest.raises(Stopped):
        asyncio.run(expand(SimpleNamespace(ask=ask),tasks,events,dict.fromkeys(events,[]),think=False))
    assert drained==[True]


def test_mixed_recursion_and_audits_use_global_task_and_video_ids(monkeypatch,tmp_path):
    monkeypatch.setattr(config,'DATA',tmp_path)
    async def ask(role,data,*args,**kw):
        if role=='stage':
            return dict(tasks=[dict(name='Single group',description='Operation',stages=[
                dict(name='Stage',goal='Complete',through={'V1':'E2'})])])
        if role=='mode':
            return one_mode(data)
        if role=='substage':
            assert list(data['observations'])==['V1']
            return dict(peel(data),reason='V1 can be split.')
        if role=='verifier':
            return dict(reviews=[],warnings=['Check M1 and SubS1 in V1'],revision='')
        assert role=='labels'
        return dict(fixes=[dict(id='SubM1',name='Start',description='Complete the action.',reason='Supported by V1')])
    videos = [dict(id=v,duration=2) for v in ('a','b')]
    plan = dict(tasks=[dict(stages=[dict(ends={v:2})]) for v in ('V1','V2')])
    result = asyncio.run(separate(SimpleNamespace(ask=ask,usage={}),dict(a=None,b=None),videos,
        dict(strategy='full',quality='standard',name='Mixed tasks',id='test',max_depth=2),lambda *_:None,
        [(dict(events=source(2)),[]) for _ in videos],plan,dict(V1='a',V2='b')))
    assert result['warnings']==['Check T1M1 and T1SubS1 in V1','Check T2M1 and T2SubS1 in V2']
    assert [r['id'] for r in result['label_fixes']]==['T1SubM1','T2SubM1']
    assert result['recursion'][3]['reason']=='V2 can be split.'
    assert result['recursion'][-1]['path']==['T2M1','T2SubM2']
    assert result['recursion'][-1]['members']==['V2']
