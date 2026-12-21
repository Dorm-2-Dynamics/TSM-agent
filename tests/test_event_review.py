"""Offline checks for the single batch review and its timeline edits."""
from copy import deepcopy
import json
import pytest

from agents.event_review import apply_review, review_inputs
from core.config import CFG


def event(start, end, action='In progress'):
    return dict(start=start, end=end, action=action, before='Before', after='After', uncertain=False)


def edit(first, last, *ends):
    return dict(first=first, last=last, reason='The frames and state changes support this adjustment.',
                replacement=[dict(end=t, action='Completed', before='Initial', after='Final', uncertain=False)
                             for t in ends])


def captures():
    rows = [event(i, i+1) for i in range(4)]
    frames = [(i/2, f'private-{i}.jpg') for i in range(8)]
    return dict(V1=(dict(events=rows, duration=4, task='Private summary'), frames),
                V2=(dict(events=[event(0, 2, 'Repeated action')], duration=2), frames[:4]))


def answer(*edits):
    return dict(trajectories=dict(V1=dict(reason='Check the state.', edits=list(edits)),
                                  V2=dict(reason='The observed paths differ. Keep both.', edits=[])))


def test_budget_preserves_all_trajectories_and_events(monkeypatch):
    source = captures()
    source['V1'][0]['events'][0]['metadata'] = 'Private marker'
    monkeypatch.setitem(CFG, 'event_review_max_frames', 9)
    data, images, times = review_inputs(source)
    assert len(images)==9 and len(times['V2'])==4
    assert list(data['trajectories']) == ['V1','V2']
    assert all(sorted(set(seq)) == seq for seq in times.values())
    assert len(data['trajectories']['V1']['events']) == 4
    assert {lab.split()[1] for lab,_ in images if lab.startswith('V1 ')} == {'E1','E2','E3','E4'}
    assert 'Private' not in json.dumps(data, ensure_ascii=False)
    assert 'private' not in json.dumps([lab for lab,_ in images])
    monkeypatch.setitem(CFG, 'event_review_max_frames', 2)
    data, images, _ = review_inputs(source)
    assert [lab.split()[0] for lab,_ in images] == ['V1','V2']
    assert len(data['trajectories']['V1']['events']) == 4


def test_merge_and_split_use_original_indices_and_preserve_other_routes():
    source = captures()
    original = deepcopy(source)
    _, images, times = review_inputs(source)
    assert images[2][0] == 'V1 E2 1.000s'
    reply = answer(edit('E1','E2',2), edit('E4','E4',3.5,4))
    new, audit = apply_review(reply, source, times)
    assert [(e['start'],e['end']) for e in new['V1'][0]['events']] == [(0,2),(2,3),(3,3.5),(3.5,4)]
    assert new['V2']==source['V2'] and source==original
    assert len(audit['trajectories']['V1']['edits'])==2
    assert audit['trajectories']['V2']['reason']=='The observed paths differ. Keep both.'


def test_adjusted_cut_resolves_to_presented_frame():
    source = captures()
    source['V1'][1][3] = (1.508333333, 'a.jpg')
    _, images, times = review_inputs(source)
    assert images[3][0]=='V1 E2 1.508s'
    changed, _ = apply_review(answer(edit('E1','E2',1.508,2)), source, times)
    first, second = changed['V1'][0]['events'][:2]
    assert first['end'] == second['start'] == 1.508333333


def test_unchanged_endpoints_cannot_replace_original_text_or_consume_a_range():
    source = captures()
    original = deepcopy(source)
    noop = edit('E1','E2',1,2)
    noop['replacement'][0]['uncertain'] = True
    times = review_inputs(source)[2]
    revised, audit = apply_review(answer(noop,edit('E3','E4',4)),source,times)
    assert source == original
    assert revised['V1'][0]['events'][:2] == original['V1'][0]['events'][:2]
    assert [e['end'] for e in revised['V1'][0]['events']] == [1,2,4]
    row = audit['trajectories']['V1']
    assert len(row['edits'])==1 and row['edits'][0]['first']=='E3'
    assert 'E1–E2' in row['skipped'][0] and not audit.get('warnings')
    revised, _ = apply_review(answer(noop,edit('E2','E3',3)),source,times)
    assert [e['end'] for e in revised['V1'][0]['events']] == [1,3,4]


def test_rounded_frame_resolving_to_same_cut_is_ignored():
    source = captures()
    events, frames = source['V1'][0]['events'], source['V1'][1]
    frames[2] = (1.000333333, 'frame.jpg')
    events[0]['end'] = events[1]['start'] = frames[2][0]
    revised, audit = apply_review(answer(edit('E1','E2',1,2)),source,review_inputs(source)[2])
    assert revised == source
    row = audit['trajectories']['V1']
    assert row['skipped'] and not row['edits']


@pytest.mark.parametrize('bad',[
    [edit('E2','E1',1)], [edit('E1','E8',8)], [edit('E1','E2',1.8)],
    [edit('E1','E2')], [edit('E1','E2',1.1,2)], [edit('E1','E2',-1,2)],
    [edit('E1','E2',1.5,1.5,2)],
    [edit('E1','E2',2),edit('E2','E3',3)], [edit('E2','E3',float('nan'),3)],
    [edit('E1','E2',True,2)], [edit('E1','E2',0,2)],
])
def test_reject_invalid_edits_without_mutating_input(bad):
    source = captures()
    before = deepcopy(source)
    with pytest.raises(ValueError):
        apply_review(answer(*bad), source, review_inputs(source)[2])
    assert source == before


def test_missing_or_unknown_trajectory_and_unsupported_cut():
    source = captures()
    times = review_inputs(source)[2]
    reply = answer(edit('E1','E2',2))
    missing = reply['trajectories'].pop('V2')
    for extra in ({}, {'V3':missing}):
        reply['trajectories'].update(extra)
        with pytest.raises(ValueError, match='cover every input video'):
            apply_review(reply, source, times)
    times['V1'] = [1.5, 2.5]
    with pytest.raises(ValueError, match='both sides'):
        apply_review(answer(edit('E1','E2',1.5,2)), source, times)
