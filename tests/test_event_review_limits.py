"""Exercise the request actually handed to the SDK. No network or credentials."""
import asyncio
import json
from types import SimpleNamespace

import httpx
import openai
import pytest

from agents.event_review import review_events, review_inputs
from core import qwen_client
from core.config import CFG


def batch(frame, sizes=(51,55,49,52,52,58)):
    captures = {}
    for i, size in enumerate(sizes, 1):
        events = [dict(start=j, end=min(size/2,j+1), action='Continuous movement',
                       before='Original state', after='New state', uncertain=False)
                  for j in range((size+1)//2)]
        captures[f'V{i}'] = (dict(events=events, duration=size/2),
                             [(j/2,frame) for j in range(size)])
    return captures


@pytest.mark.parametrize('sizes', [(109,142,152,179,103,107), (51,55,49,52,52,58)])
def test_review_always_below_base64_limit(monkeypatch, sizes):
    captures = batch('unused.jpg', sizes)
    for budget, expected in ((180,180),(320,250),(999,250)):
        monkeypatch.setitem(CFG,'event_review_max_frames',budget)
        data, images, times = review_inputs(captures)
        assert len(images) == expected
        assert set(data['trajectories']) == set(times) == set(captures)
        for v,(obs,_) in captures.items():
            assert list(data['trajectories'][v]['events'].values()) == obs['events']
            assert times[v] and times[v] == sorted(set(times[v]))


def client(monkeypatch, tmp_path, failure=None, sizes=(8,8)):
    monkeypatch.delenv('TSM_OFFLINE', raising=False)
    frame = tmp_path/'sample.jpg'
    frame.write_bytes(b'x'*1024)
    captures = batch(frame,sizes)
    seen = []
    async def create(**args):
        content = args['messages'][1]['content']
        seen.append(content)
        if failure and (len(seen)==1 or failure=='always'):
            request = httpx.Request('POST','https://example.invalid')
            response = httpx.Response(400, request=request, headers={'x-request-id':'0123456789abcdef'})
            msg = 'Invalid parameter' if failure=='other' else 'Too many images'
            raise openai.BadRequestError(msg+' sk-private',response=response,body=None)
        reply = dict(trajectories={v:dict(reason='Keep the current events.',edits=[]) for v in captures})
        return SimpleNamespace(usage=None,choices=[SimpleNamespace(
            message=SimpleNamespace(content=json.dumps(reply)))])
    model = qwen_client.Qwen()
    model.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return model, captures, seen


def test_size_retry_relabels_and_keeps_all_text(monkeypatch,tmp_path):
    model, captures, seen = client(monkeypatch,tmp_path,'once')
    logs=[]
    _, audit = asyncio.run(review_events(model,captures,True,lambda _,msg: logs.append(msg)))
    assert [len(c) for c in seen]==[33,17]
    assert seen[0][0] == seen[1][0]
    assert audit['frame_count']==8 and '8 frames' in logs[-1]
    expected, images, times = review_inputs(captures,limit=8)
    assert json.loads(seen[1][0]['text'])==expected
    assert [x['text'] for x in seen[1][1::2]]==[label for label,_ in images]
    assert {v:r['frame_times'] for v,r in audit['trajectories'].items()}==times
    assert model.usage['by_role']=={'event_review':1}


@pytest.mark.parametrize('failure,attempts',[('always',2),('other',1)])
def test_reject_persistent_or_unrelated_error(monkeypatch,tmp_path,failure,attempts):
    model, captures, seen = client(monkeypatch,tmp_path,failure)
    with pytest.raises(ValueError) as error:
        asyncio.run(review_events(model,captures,True))
    assert len(seen)==attempts
    assert '0123456789abcdef' in str(error.value)
    assert 'sk-private' not in str(error.value)


def test_local_body_limit_prevents_oversized_sdk_call(monkeypatch,tmp_path):
    model, captures, seen = client(monkeypatch,tmp_path)
    monkeypatch.setattr(qwen_client,'REVIEW_BODY_LIMIT',20000)
    _, audit = asyncio.run(review_events(model,captures,True))
    assert len(seen)==1 and model.count==1 and audit['frame_count']==8
    monkeypatch.setattr(qwen_client,'REVIEW_BODY_LIMIT',1)
    with pytest.raises(qwen_client.VisualLimitError):
        asyncio.run(review_events(model,captures,True))
    assert len(seen)==1


def test_block_too_many_images_before_read_or_send(monkeypatch,tmp_path):
    model, _, seen = client(monkeypatch,tmp_path)
    with pytest.raises(qwen_client.VisualLimitError,match='250'):
        asyncio.run(model.ask('event_review',{},[('label','missing.jpg')]*251))
    assert not seen


def test_account_error_is_not_a_visual_limit():
    response = httpx.Response(400,request=httpx.Request('POST','https://example.invalid'))
    err = openai.BadRequestError('private',response=response,body={'code':'AccessDenied'})
    message = qwen_client._status_error(err,'event_review',180)
    assert '400' in str(message) and 'private' not in str(message) and 'AccessDenied' not in str(message)
    assert not isinstance(message,qwen_client.VisualLimitError)
