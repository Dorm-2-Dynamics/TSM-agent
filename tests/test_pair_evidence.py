"""Offline tests of the two visual judges, including the client's validation retry."""
import asyncio
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from agents.dual_review import Evidence, compare_batch
from core import qwen_client
from core.config import CFG
from core.jobs import Stopped
from core.qwen_client import InvalidReply, VisualLimitError


PAIRS = [('A', 'B'), ('B', 'C')]


def run(model, frame, audit):
    # A spans two recordings, and both A and B occur in V1.
    parts = {'A':{'V1':(0,1), 'V2':(0,1)}, 'B':{'V1':(1,2)}, 'C':{'V3':(0,1)}}
    tree = SimpleNamespace(parts={m:{v:dict(start=a,end=b) for v,(a,b) in videos.items()}
                                  for m,videos in parts.items()})
    events = {v:[dict(start=i,end=i+1) for i in range(2)] for v in ('V1','V2','V3')}
    frames = {v:[(i/8,frame) for i in range(16)] for v in events}
    source = Evidence(tree, events, frames, {}, None, {})
    modes = {m:dict(spans={v:dict(events=[f'E{a+1}'], partial=[], uncertain=False)
                           for v,(a,b) in videos.items()}) for m,videos in parts.items()}
    context = dict(modes=modes, observations={v:{'E1':{},'E2':{}} for v in events})
    original = deepcopy(context)
    rows = asyncio.run(compare_batch(model, source, context, {m:{} for m in modes}, PAIRS, False, audit))
    assert context == original  # Frame IDs belong only to the current gallery.
    return rows


def valid_reply(role, data, labels):
    index = {}
    for label in labels:
        frame, v, mid, _ = label.split()
        index.setdefault((mid,v), []).append(frame)
    local = role == 'dynamics_reviewer'
    checks = {}
    for key, pair in data['pairs'].items():
        evidence = []
        for mid in pair:
            mode = data['modes'][mid]
            for v, span in (mode if local else mode['spans']).items():
                assert span['frame_ids'] == index[mid,v]
                evidence.append(span['frame_ids'][0])
        votes = dict(decision='same') if local else dict(entry='same',exit='same',context='same')
        checks[key] = dict(**votes, evidence=evidence, reason='Sufficient evidence')
    return dict(checks=checks)


@pytest.mark.parametrize('axis',['dynamics','progress'])
@pytest.mark.parametrize('fixed',[True,False])
def test_retry_names_the_missing_member_and_preserves_verified_pairs(monkeypatch,tmp_path,axis,fixed):
    model = qwen_client.Qwen()
    frame = tmp_path / 'frame.jpg'
    frame.write_bytes(b'local fixture')
    attempts = []

    async def create(**kwargs):
        payload = kwargs['messages'][1]['content']
        data = json.loads(payload[0]['text'])
        labels = [entry['text'] for entry in payload[1:-1:2]]
        role = 'progress_reviewer' if 'profiles' in data else 'dynamics_reviewer'
        reply = valid_reply(role, data, labels)
        if role == axis+'_reviewer':
            if attempts:
                assert all(token in payload[-1]['text'] for token in ('P1','A/V2','frame_ids'))
            if not fixed or not attempts:
                ids = reply['checks']['P1']['evidence']
                ids[1] = ids[0]  # Repeating A/V1 cannot substitute for A/V2.
            attempts.append(role)
        message = SimpleNamespace(content=json.dumps(reply))
        return SimpleNamespace(usage=None, choices=[SimpleNamespace(message=message)])

    model.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(qwen_client,'credentials',lambda:pytest.fail('unexpected real client'))
    monkeypatch.delenv('TSM_OFFLINE', raising=False)
    audit = dict(frames=0)
    rows = run(model,frame,audit)
    assert len(attempts)==2 and model.count==3
    good, suspect = rows['B','C'], rows['A','B']
    assert good['dynamics']==good['progress']=='same'
    assert len(good[axis+'_evidence'])==2
    assert suspect['dynamics' if axis=='progress' else 'progress']=='same'
    if fixed:
        assert suspect[axis]=='same' and len(suspect[axis+'_evidence'])==3
        assert not audit.get('notes')
    else:
        assert suspect[axis]=='uncertain' and not suspect[axis+'_evidence']
        assert 'A/V2' in suspect[axis+'_reason'] and 'A/V2' in audit['notes'][0]
        if axis=='progress':
            assert set(suspect['conditions'].values())=={'uncertain'}


@pytest.mark.parametrize('damage',['omitted','cross_pair','unknown','bad_vote','missing_reason'])
def test_invalid_final_item_cannot_be_approved_or_supply_evidence(damage):
    async def ask(role,data,frames,*,validate,**kwargs):
        reply = valid_reply(role,data,[label for label,_ in frames])
        if role=='progress_reviewer':
            validate(reply)
            return reply
        checks = reply['checks']
        if damage=='omitted':
            del checks['P1']
        elif damage=='cross_pair':
            checks['P1']['evidence'].append(checks['P2']['evidence'][-1])
        elif damage=='unknown':
            checks['P1']['evidence'].append('F9999')
        elif damage=='bad_vote':
            checks['P1']['decision'] = []
        else:
            del checks['P1']['reason']
        with pytest.raises(ValueError, match='P1'):
            validate(reply)
        raise InvalidReply('invalid item',reply)

    audit = dict(frames=0)
    rows = run(SimpleNamespace(ask=ask),None,audit)
    assert rows['A','B']['dynamics']=='uncertain' and not rows['A','B']['dynamics_evidence']
    assert rows['B','C']['dynamics']=='same' and 'P1' in audit['notes'][0]


def test_rebuild_index_after_gallery_shrinks(monkeypatch):
    monkeypatch.setitem(CFG,'global_review_max_frames',144)
    sizes = []
    async def ask(role,data,frames,*,validate,**kwargs):
        sizes.append(len(frames))
        reply = valid_reply(role,data,[label for label,_ in frames])
        if len(frames)>8:
            raise VisualLimitError('too many',local=True)
        validate(reply)
        return reply
    run(SimpleNamespace(ask=ask),None,dict(frames=0))
    assert sizes==[20,8,20,8]


@pytest.mark.parametrize('failure',[Stopped(),ConnectionError('lost'),InvalidReply('json'),
    InvalidReply('full failure',dict(checks={'P1':{},'P2':{}})),
    InvalidReply('unknown pair',dict(checks={'P3':{}}))])
def test_unrecoverable_batch_and_cancellation_propagate(failure):
    async def ask(*args,**kwargs):
        raise failure
    with pytest.raises(type(failure)) as caught:
        run(SimpleNamespace(ask=ask),None,dict(frames=0))
    assert caught.value is failure
