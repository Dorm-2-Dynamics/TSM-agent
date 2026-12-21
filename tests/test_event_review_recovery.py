"""Exercise the client retry and post-validation isolation with scripted SDK replies."""
import asyncio
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from agents.event_review import review_events
from core.jobs import Stopped
from core.qwen_client import Qwen, RequestLimit


def batch(frame):
    # Six videos with eight one-second events and sixteen frames each.
    return {f'V{i}': (dict(duration=8, events=[
            dict(start=j, end=j+1, action='Action', before='Initial', after='Final', uncertain=False)
            for j in range(8)]), [(j/2,frame) for j in range(16)]) for i in range(1,7)}


def edit(first,last,*ends):
    return dict(first=first, last=last, reason='Visible change', replacement=[
        dict(end=t,action='Corrected',before='Before',after='After',uncertain=True) for t in ends])


def reply():
    return dict(trajectories={f'V{i}':dict(reason='Review complete.',edits=[]) for i in range(1,7)})


@pytest.fixture
def run(tmp_path,monkeypatch):
    frame = tmp_path/'test.jpg'
    frame.write_bytes(b'local JPEG fixture')
    monkeypatch.delenv('TSM_OFFLINE',raising=False)

    def execute(*replies):
        captures = batch(frame)
        before = deepcopy(captures)
        client = Qwen()
        messages = []
        async def create(**args):
            content = args['messages'][1]['content']
            assert len([c for c in content if c['type']=='image_url']) == 96
            messages.append(content[-1].get('text'))
            response = replies[len(messages)-1]
            if isinstance(response,BaseException):
                raise response
            raw = json.dumps(response) if not isinstance(response,str) else response
            return SimpleNamespace(usage=None,choices=[SimpleNamespace(
                message=SimpleNamespace(content=raw))])
        client.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        result,audit = asyncio.run(review_events(client,captures,True))
        assert captures == before and audit['frame_count']==96
        return result,audit,messages,before
    return execute


def test_noop_in_last_video_keeps_all_valid_edits_without_paying_for_retry(run):
    response = reply()
    response['trajectories']['V1']['edits'] = [edit('E1','E2',2)]
    response['trajectories']['V6']['edits'] = [edit('E1','E2',1,2),edit('E6','E6',5.5,6)]
    result,audit,messages,before = run(response)
    assert len(messages)==1 and not audit.get('warnings')
    assert len(result['V1'][0]['events'])==7 and len(result['V6'][0]['events'])==9
    assert result['V6'][0]['events'][:2]==before['V6'][0]['events'][:2]
    last = audit['trajectories']['V6']
    assert len(last['skipped'])==1 and len(last['edits'])==1 and last['after_count']==9


@pytest.mark.parametrize('fixed',[True,False])
def test_bad_trajectory_retries_first_then_isolates_whole_trajectory(run,fixed):
    invalid = reply()
    invalid['trajectories']['V3']['edits'] = [edit('E1','E2',2)]
    invalid['trajectories']['V6']['edits'] = [edit('E1','E2',2),edit('E4','E4',3.25,4)]
    latest = deepcopy(invalid)
    latest['trajectories']['V1']['edits'] = [edit('E1','E2',1.5,2)]
    latest['trajectories']['V3']['edits'] = []
    if fixed:
        latest['trajectories']['V6']['edits'][-1] = edit('E4','E4',3.5,4)
    result,audit,messages,before = run(invalid,latest)
    assert len(messages)==2 and 'V6' in messages[-1] and '3.25' in messages[-1]
    assert result['V3']==before['V3']
    assert result['V1'][0]['events'][0]['end']==1.5
    row = audit['trajectories']['V6']
    if fixed:
        assert not audit.get('warnings') and len(row['edits'])==2
    else:
        assert result['V6']==before['V6']
        assert row['fallback'] and row['skipped'] and not row['edits']
        assert len(audit['warnings'])==1 and 'V6' in audit['warnings'][0]


def test_omitted_trajectory_keeps_only_original_events_for_that_video(run):
    partial = reply()
    del partial['trajectories']['V5']
    partial['trajectories']['V1']['edits'] = [edit('E2','E3',3)]
    result,audit,messages,before = run(partial,partial)
    assert len(messages)==2 and result['V5']==before['V5']
    assert len(result['V1'][0]['events'])==7 and len(audit['warnings'])==1
    assert 'V5' in audit['warnings'][0] and audit['trajectories']['V5']['fallback']


@pytest.mark.parametrize('failure',['invalid JSON',{},dict(trajectories=[]),dict(trajectories={'V1':None})])
def test_invalid_batch_returns_initial_observations_with_warning(run,failure):
    result,audit,messages,before = run(failure,failure)
    assert len(messages)==2 and result==before and audit['warnings']
    assert all(row['fallback'] and not row['edits'] and row['before_count']==row['after_count']
               for row in audit['trajectories'].values())


def test_unknown_alias_never_reassigns_trajectory(run):
    invalid = reply()
    invalid['trajectories']['V1']['edits'] = [edit('E1','E2',2)]
    invalid['trajectories']['V9'] = invalid['trajectories'].pop('V2')
    result,audit,messages,before = run(invalid,invalid)
    assert len(messages)==2 and result==before and len(audit['warnings'])==1
    assert set(audit['trajectories'])==set(before)


@pytest.mark.parametrize('failure',[Stopped,asyncio.CancelledError,RequestLimit,ConnectionError])
def test_cancellation_and_service_failures_are_not_invalid_replies(run,failure):
    with pytest.raises(failure):
        run(failure())
