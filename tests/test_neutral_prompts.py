"""Guard against task-specific examples and cross-branch label corrections."""
import asyncio
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from agents.consistency import check_labels


PROMPTS = Path(__file__).resolve().parents[1] / 'prompts'


@pytest.mark.parametrize('role,key', [
    ('observer', 'events'), ('event_review', 'trajectories'),
    ('split_review', 'proposals'), ('split_check', 'checks'),
    ('stage', 'tasks'), ('mode', 'groups'), ('substage', 'stages'), ('submode', 'groups'),
    ('mode_review', 'proposals'), ('mode_check', 'checks'),
    ('mode_profile', 'profiles'), ('global_candidates', 'groups'),
    ('dynamics_reviewer', 'checks'), ('progress_reviewer', 'checks'), ('global_check', 'checks'),
    ('verifier', 'reviews'), ('inspect', 'boundaries'), ('labels', 'fixes'), ('baseline', 'tasks')
])
def test_prompt_has_abstract_schema_only(role, key):
    prompt = (PROMPTS / (role + '.md')).read_text('utf-8')
    schema, = [json.loads(line) for line in prompt.splitlines() if line.startswith('{')]
    assert key in schema
    assert all(re.fullmatch(r'<[^>]+>', value) for value in
               re.findall(r':\s*"([^"]*)"', json.dumps(schema, ensure_ascii=False)))


@pytest.mark.parametrize('path', sorted(PROMPTS.glob('*.md')), ids=lambda p: p.stem)
def test_task_neutral_language_in_every_template(path):
    prompt = path.read_text('utf-8')
    # Match standalone terms so ordinary schema words like "replacement" stay valid.
    specific = re.compile(
        r"\d|\.mp4\b|\be\.g\.|\b(?:examples?|samples? of tasks|left|right|leftward|rightward|"
        r"grasp(?:s|ing|ed)?|fold(?:s|ing|ed)?|pick(?:s|ing|ed)?|plac(?:e|es|ed|ing)|"
        r"reset(?:s|ting)?|outbound|dual[- ]arm|grippers?|robot(?:ic)? arms?|"
        r"clothes|clothing|garments?|(?:t[- ]?)?shirts?|(?:towers? of )?hanoi|"
        r"carts?|cars?|box(?:es)?|(?:blue|orange) blocks?)\b",
        re.IGNORECASE,
    )
    assert specific.search(prompt) is None
    assert re.search(r"\bidentifiers?\b", prompt, re.IGNORECASE)
    assert re.search(r"\bpaths?\b", prompt, re.IGNORECASE)
    assert "motion" not in prompt.lower()
    assert not re.search(r"[\u3400-\u9fff]", prompt)


def branch(sid, mid, videos, start, end, children=()):
    segments = [dict(video_id=v, start=start, end=end) for v in videos]
    mode = dict(id=mid, name='Mode', description='Description', segments=segments, stages=list(children))
    return dict(id=sid, name='Stage', goal='Goal', modes=[mode])


def test_manual_labels_anonymize_every_video_and_follow_its_own_branch():
    videos = [f'private-{i}.mp4' for i in range(5)]
    events = {v: [dict(start=i, end=i+1, action='Observation', before='Original state', after='New state',
                       uncertain=False, filename=v) for i in range(2)] for v in videos}
    groups = []
    for i, members in enumerate([videos[:4], videos[4:]]):
        children = [branch(f'T2SubS{j}', f'T2SubM{j}', members, t, t+1)
                    for t, j in enumerate([2*i+2, 2*i+1])]
        groups.extend(branch('T2S1', f'T2M{i+1}', members, 0, 2, children)['modes'])
    task = dict(stages=[dict(id='T2S1', modes=groups)])

    async def ask(role, data, **kwargs):
        assert role == 'labels' and 'private-' not in json.dumps(data)
        first, second, third, fourth = data
        assert first['parent'] == second['parent'] == 'T2M1'
        assert third['ancestors'] == [dict(stage='T2S1', mode='T2M2')]
        assert [r['video'] for r in first['evidence']] == ['V1', 'V2', 'V3', 'V4']
        assert third['evidence'][0]['video'] == 'V5'
        for row in (first, second):
            assert all(r['path'] == ['T2SubM2', 'T2SubM1'] for r in row['evidence'])
        for row in (third, fourth):
            assert row['evidence'][0]['path'] == ['T2SubM4', 'T2SubM3']
        event, = second['evidence'][0]['events']
        assert event == dict(id='E2', start=1, end=2, partial=False, action='Observation',
                             before='Original state', after='New state', uncertain=False)
        return dict(fixes=[])

    assert asyncio.run(check_labels(SimpleNamespace(ask=ask), [task], events)) == []


def test_labels_do_not_correct_primary_nodes_or_infer_crossing_events():
    stage = branch('SubS1', 'SubM1', ['v'], 0, 1)
    primary = branch('S1', 'M1', ['v'], 0, 1, [stage])
    events = {'v': [dict(start=0, end=2, action='Crosses a boundary')]}

    async def ask(role, data, **kwargs):
        row, = data
        assert row['parent']=='M1'
        assert row['events'] == [[]]
        assert row['evidence'][0]['events'][0]['partial']
        for node in ('S1', 'M1'):
            with pytest.raises(ValueError, match='Invalid node ID'):
                kwargs['validate'](dict(fixes=[dict(id=node, name='Changed', description='Edited', reason='Edited')]))
        return dict(fixes=[])

    model = SimpleNamespace(ask=ask)
    assert asyncio.run(check_labels(model, [dict(stages=[primary])], events)) == []
    assert asyncio.run(check_labels(model, [dict(stages=[branch('S1','M1',['v'],0,1)])], events)) == []


def test_reject_reason_that_joins_mutually_exclusive_paths():
    groups = []
    events = {}
    for i,v in enumerate(['a','b'],1):
        child = branch(f'SubS{i}',f'SubM{i}',[v],0,1)
        groups.extend(branch('S1',f'M{i}',[v],0,1,[child])['modes'])
        events[v]=[dict(start=0,end=1,action='Observation')]
    async def ask(role,data,**kwargs):
        return dict(fixes=[dict(id='SubM2',name='Incorrect edit',description='Incorrect edit',reason='Observed in sequence with SubS1'),
                           dict(id='SubS2',name='Correct',description='Evidence',reason='Matches the record for SubM2')])
    edits=asyncio.run(check_labels(SimpleNamespace(ask=ask),
        [dict(stages=[dict(id='S1',modes=groups)])],events))
    assert [e['id'] for e in edits]==['SubS2']
    assert groups[1]['stages'][0]['modes'][0]['name']=='Mode'
