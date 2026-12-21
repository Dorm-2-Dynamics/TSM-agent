"""Strict per-video cuts and actionable, task-agnostic validation feedback."""
from copy import deepcopy

import pytest

from agents.sequence import stage_index


def observations(**sizes):
    return {v: {f'E{i+1}': {} for i in range(size)} for v, size in sizes.items()}


def task(*steps):
    return dict(name='Task', description='State change', stages=[
        dict(name='Stage', goal='Visible outcome', through=step) for step in steps])


@pytest.mark.parametrize('bad,reason', [
    ('E2', 'repeats'), ('E1', 'precedes'), ('E9', 'does not exist'), (None, 'Invalid event ID'), ('E01', 'Invalid event ID'),
])
def test_cut_error_identifies_task_stage_video_and_remaining_events(bad, reason):
    plan = dict(tasks=[
        task(dict(V1='E1')),
        task(dict(V2='E2'), dict(V2=bad)),
    ])
    original = deepcopy(plan)
    with pytest.raises(ValueError) as raised:
        stage_index(plan, observations(V1=1, V2=5))
    error = str(raised.value)
    for text in ('Task 2', 'Stage 2', 'through.V2', reason, 'E3 to E5'):
        assert text in error
    assert plan == original


def test_exhausted_video_must_not_advance_to_an_invented_event():
    events = observations(V1=1, V2=10)
    plan = dict(tasks=[task(dict(V1='E1', V2='E2'), dict(V1='E1', V2='E10'))])
    with pytest.raises(ValueError) as raised:
        stage_index(plan, events)
    error = str(raised.value)
    assert 'through.V1' in error and 'already covered through the final event E1' in error and 'omit' in error
    assert 'E2' not in error
    del plan['tasks'][0]['stages'][1]['through']['V1']
    rows = stage_index(plan, events)
    assert rows['S2']['spans'] == {'V2': [f'E{i}' for i in range(3, 11)]}


def test_retry_reports_independent_errors_without_cascading_from_bad_cut():
    plan = dict(tasks=[task(dict(V1='E2', V2='E1', V3='E1'),
                           dict(V1='E2', V2='E4'), dict(V1='E9'))])
    with pytest.raises(ValueError) as raised:
        stage_index(plan, observations(V1=4, V2=2, V3=3))
    error = str(raised.value)
    assert 'through.V1 E2' in error and 'through.V2 E4' in error and 'V3 covers only through E1' in error
    assert 'E9' not in error
    assert len(error) < 300
