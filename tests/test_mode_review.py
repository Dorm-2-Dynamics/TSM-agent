"""Exercise actual orchestration, including mixed-task renumbering and final media export."""
import asyncio
from copy import deepcopy
import json

import pytest

from agents import sampling
from agents.orchestrator import analyze
from core import config
from core.jobs import Stopped
from core.qwen_client import RequestLimit, VisualLimitError, requests_left
from tools.exporter import export_bundle
from tools.reproduce import fixture_video


def proposal(kind, source, target):
    return dict(kind=kind, source=source, target=target, name='Updated name', description='Same process',
                reason='Proposer-only evidence')


class Model:
    def __init__(self, replies, *, mixed=False):
        self.replies = iter(replies)
        self.mixed = mixed
        self.calls, self.usage = [], {}
        self.count = 0

    async def ask(self, role, data, frames=(), *, validate, **kwargs):
        assert requests_left(self) > 0
        self.count += 1
        if role == 'observer':
            result = dict(events=[dict(end=i, action=f'Action {i}', before='Start', after='End', uncertain=False)
                                  for i in range(1, 5)])
        elif role == 'event_review':
            result = dict(trajectories={v: dict(reason='Observations complete.', edits=[]) for v in data['trajectories']})
        elif role == 'stage':
            ids = list(data['observations'])
            groups = [[v] for v in ids] if self.mixed else [ids]
            result = dict(tasks=[dict(name='Operation', description='Review the process.', stages=[
                dict(name=f'Stage {i}', goal='Change', through=dict.fromkeys(group, f'E{i}'))
                for i in range(1, 5)]) for group in groups])
        elif role == 'mode':
            result = dict(groups={})
            for sid, stage in data['stages'].items():
                members = list(stage['spans'])
                groups = [[v] for v in members] if sid == 'S1' else [members]
                result['groups'][sid] = [dict(name='Original name', description='Process', ids=g) for g in groups]
        elif role == 'verifier':
            result = dict(warnings=[], revision='', reviews=[])
        else:
            assert role in ('mode_review', 'mode_check') and frames
            assert 'private' not in str(data) and 'duration' not in str(data)
            assert all(p.is_file() for _, p in frames)
            pairs = data['pairs'] if role == 'mode_review' else data['pairs'].values()
            for pair in pairs:
                assert pair['relation'] == 'adjacent'
                a, b = pair['modes']
                assert pair['videos'] == [v for v, route in data['paths'].items()
                                          if (a, b) in zip(route, route[1:])]
            self.calls.append((role, deepcopy(data), list(frames)))
            reply = next(self.replies)
            if isinstance(reply, Exception):
                raise reply
            if role == 'mode_review':
                result = dict(summary='Compare frames and text.', proposals=reply)
            else:
                assert 'Proposer-only' not in str(data) and 'source' not in str(data)
                checks = {}
                assert len(reply) == len(data['pairs'])
                for (key, pair), (decision, weak) in zip(data['pairs'].items(), reply):
                    evidence = [label.split()[0] for label, _ in frames
                                if label.split()[-1] == key and label.split()[2] in pair['modes']
                                and label.split()[1] in pair['videos']]
                    if decision == 'bad':
                        decision, evidence = 'serial', evidence[:1]
                    checks[key] = dict(decision=decision, weak=weak, reason='Independent verdict', evidence=evidence)
                result = dict(checks=checks)
        validate(result)
        return result


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'DATA', tmp_path/'workspace')
    monkeypatch.setitem(config.CFG, 'global_review_rounds', 0)
    monkeypatch.setitem(config.CFG, 'split_review_rounds', 0)
    videos = [dict(id=f'private{i}', name=f'private{i}.mp4', duration=4, width=480, height=270, fps=10)
              for i in range(1, 3)]
    paths = {v['id']: tmp_path/v['name'] for v in videos}

    def execute(model, quality='standard', real=False, count=2):
        def fake(path, folder, a, b, fps, width):
            frames = []
            for i in range(int(a*fps), int(b*fps)):
                f = folder/f'{path.stem}-{i}.jpg'
                f.write_bytes(f.name.encode())
                frames.append((i/fps, f))
            return frames
        if real:
            for p in paths.values():
                fixture_video(p, 'AB', [1, 2, 3, 4])
        else:
            monkeypatch.setattr(sampling, 'sample_frames', fake)
        job = dict(id='job', name='private', strategy='full', quality=quality, max_depth=1)
        result = asyncio.run(analyze(model, paths, videos[:count], job, lambda *_: None))
        assert not any(config.DATA.glob('frames-*'))
        if real:
            export_bundle(result, tmp_path/'out', paths, clips=True)
        return result
    return execute


def test_three_rounds_on_real_frames_and_export(run, tmp_path):
    model = Model([[proposal('serial', 'M3', 'M1'), proposal('absorb', 'M5', 'M4')],
                   [('serial', ''), ('absorb', 'M5')],
                   [proposal('serial', 'M3', 'M2')], [('serial', '')], []])
    result = run(model, quality='fast', real=True)
    assert not result['warnings']
    assert [x[0] for x in model.calls] == ['mode_review', 'mode_check']*2 + ['mode_review']
    assert model.calls[2][1]['paths'] == {'V1': ['M1', 'M4'], 'V2': ['M2', 'M3', 'M4']}
    assert model.calls[4][1]['modes']['M1']['spans']['V1']['events'] == ['E1', 'E2']
    assert model.calls[4][1]['modes']['M4']['spans']['V2']['events'] == ['E3', 'E4']
    assert all(len(v) == 4 for v in result['events'].values())
    audit, = result['mode_review']['tasks']
    assert (audit['before'], audit['after']) == (5, 3)
    assert len(audit['original']['stages']) == 4 and len(audit['original_recursion']) == 5
    assert len(audit['rounds']) == 3 and audit['stop'] == 'No new merge proposals'
    p, w = audit['rounds'][0]['proposals']
    assert w['name'] == 'Original name' and w['applied'] and p['applied']
    assert {r['video'] for r in p['evidence']} == {'V1'}
    assert {r['video'] for r in w['evidence']} == {'V1', 'V2'}
    assert {r['mode_id']:r['members'] for r in result['recursion']} == {
        'M1': ['V1'], 'M2': ['V2'], 'M4': ['V1', 'V2']}
    assert all(row['source'] == 'mode_review' for row in result['recursion'])
    out = tmp_path/'out'
    assert json.loads((out/'mode_review.json').read_text('utf8')) == result['mode_review']
    assert json.loads((out/'tsm.json').read_text('utf8'))['tasks'] == result['tasks']
    manifest = json.loads((out/'flow_manifest.json').read_text('utf8'))
    for mid, path in zip(['M1', 'M2'], manifest['levels'][0]['paths'], strict=True):
        rows = [manifest['segments'][i] for i in path]
        assert [(r['code'], r['start'], r['end']) for r in rows] == [(mid,0,2), ('M4',2,4)]
        assert all((out/r['clip']).is_file() for r in rows)
    assert all(not path.exists() for _, _, images in model.calls for _, path in images)


@pytest.mark.parametrize('kind,decision,weak', [
    ('absorb', 'serial', ''), ('serial', 'absorb', 'M5')
])
def test_same_boundary_different_kinds_preserves_substantive_target(run, kind, decision, weak):
    model = Model([[proposal(kind, 'M5', 'M4')], [(decision, weak)], []])
    result = run(model)
    audit, = result['mode_review']['tasks']
    edit, = audit['rounds'][0]['proposals']
    assert (edit['kind'], edit['decision'], edit['weak']) == (kind, decision, weak)
    assert edit['agreed'] and edit['applied'] and edit['effective_kind'] == 'absorb'
    assert edit['reason'] == 'Proposer-only evidence' and 'Independent verdict' in edit['verdict']
    assert edit['name'] == 'Original name' and edit['description'] == 'Process'
    stage = result['tasks'][0]['stages'][-1]
    mode, = stage['modes']
    assert stage['goal'] == 'Change' and stage['name'] == 'Stage 3'
    assert (mode['id'], mode['name'], mode['description']) == ('M4', 'Original name', 'Process')
    assert {(p['video_id'], p['start'], p['end']) for p in mode['segments']} == {
        ('private1', 2, 4), ('private2', 2, 4)}
    assert all(min(p['evidence']) < 3 <= max(p['evidence']) for p in mode['segments'])
    assert model.calls[-1][1]['paths'] == {'V1': ['M1','M3','M4'], 'V2': ['M2','M3','M4']}


@pytest.mark.parametrize('kind,decision,weak', [
    ('absorb', 'keep', ''), ('serial', 'uncertain', ''),
    ('absorb', 'absorb', 'M4'), ('serial', 'absorb', 'M4')
])
def test_rejection_or_wrong_absorption_direction_stops_without_changes(run, kind, decision, weak):
    model = Model([[proposal(kind, 'M5', 'M4')], [(decision, weak)]])
    result = run(model)
    report, = result['mode_review']['tasks']
    assert report['before'] == report['after'] == 5 and len(model.calls) == 2
    assert not report['rounds'][0]['proposals'][0]['applied']
    assert 'original' not in report and not result['warnings']


def test_parallel_paths_without_time_boundaries_stop_without_another_call(run):
    # Each shared node is absorbed into a different neighbour on each trajectory.
    # The resulting alternatives still share a stage, but no boundary remains.
    model = Model([[proposal('absorb','M3','M1'), proposal('absorb','M3','M2'),
                    proposal('absorb','M5','M4')],
                   [('absorb','M3'), ('absorb','M3'), ('absorb','M5')],
                   [proposal('absorb','M4','M1'), proposal('absorb','M4','M2')],
                   [('absorb','M4'), ('absorb','M4')]])
    result = run(model)
    audit, = result['mode_review']['tasks']
    assert not result['warnings'] and audit['stop'] == 'No adjacent segments'
    assert len(model.calls) == 4 and audit['after'] == 2
    stage, = result['tasks'][0]['stages']
    assert [m['id'] for m in stage['modes']] == ['M1', 'M2']


@pytest.mark.parametrize('replies', [
    [[proposal('serial','M1','M99')]],
    [[proposal('parallel','M1','M2')]],
    [[proposal('serial','M1','M2')]],
    [[proposal('absorb','M1','M5')]],
    [[proposal('serial','M3','M4')], [('parallel','')]],
    [[proposal('serial','M3','M4')], [('bad','')]],
    [[proposal('serial','M3','M4')], RequestLimit('Insufficient requests')],
    [[proposal('serial','M3','M4')], ConnectionError('Connection lost')],
])
def test_invalid_merge_does_not_cost_the_valid_tree(run, replies):
    result = run(Model(replies))
    report, = result['mode_review']['tasks']
    assert report['before'] == report['after'] == 5 and report['incomplete'] and result['warnings']
    assert all(not p['applied'] for r in report['rounds'] for p in r['proposals'])


def test_later_failure_preserves_earlier_commit_and_cancellation_propagates(run):
    result = run(Model([[proposal('serial','M4','M5')], [('serial','')], ConnectionError()]))
    audit, = result['mode_review']['tasks']
    assert audit['after'] == 4 and audit['incomplete']
    assert len(result['tasks'][0]['stages'][0]['modes']) == 2
    assert result['tasks'][0]['stages'][-1]['modes'][0]['name'] == 'Updated name'
    with pytest.raises(Stopped):
        run(Model([Stopped()]))


def test_mixed_tasks_audited_in_isolation_after_translation(run):
    model = Model([[proposal('absorb','T1M2','T1M3')], [('absorb','T1M2')], [], []], mixed=True)
    result = run(model)
    assert not result['warnings'] and len(model.calls) == 4
    for i, (_, data, frames) in enumerate(model.calls):
        n = 1 if i < 3 else 2
        assert set(data['observations']) == {f'V{n}'}
        assert all(m.startswith(f'T{n}M') for m in data['modes'])
        assert all(p.name.startswith(f'private{n}-') for _, p in frames)
    assert [r['after'] for r in result['mode_review']['tasks']] == [3, 4]
    assert {p['video_id'] for t in result['tasks'] for s in t['stages']
            for m in s['modes'] for p in m['segments']} == {'private1','private2'}


@pytest.mark.parametrize('other', ['M3','M5'])
def test_vetoed_pair_is_not_resubmitted_when_unrelated_pair_merges(run, other):
    # M3 is shared, but contracting it on V2 does not change the veto on V1.
    target = 'M2' if other == 'M3' else 'M4'
    model = Model([[proposal('serial','M3','M1'), proposal('absorb',other,target)],
                   [('keep',''), ('absorb',other)], []])
    result = run(model)
    assert result['mode_review']['tasks'][0]['after'] == (5 if other == 'M3' else 4)
    assert all(p['modes'] != ['M1','M3'] for p in model.calls[-1][1]['pairs'])


def test_new_neighbours_require_fresh_evidence_and_round_limit(run, monkeypatch):
    monkeypatch.setitem(config.CFG, 'mode_review_rounds', 1)
    model = Model([[proposal('serial','M3','M4'), proposal('absorb','M5','M4')],
                   [('serial',''), ('absorb','M5')]])
    result = run(model)
    report, = result['mode_review']['tasks']
    assert report['after'] == 4 and 'round limit' in report['stop']
    assert [item['applied'] for item in report['rounds'][0]['proposals']] == [True,False]
    monkeypatch.setitem(config.CFG, 'mode_review_rounds', 0)
    assert 'mode_review' not in run(Model([]))


def test_visual_budget_batches_checks_and_retries_smaller_overview(run, monkeypatch):
    monkeypatch.setitem(config.CFG, 'mode_review_max_frames', 8)
    model = Model([VisualLimitError('Limit exceeded'),
                   [proposal('serial','M3','M1'), proposal('serial','M3','M2'), proposal('absorb','M5','M4')],
                   [('serial',''), ('serial','')], [('absorb','M5')], []])
    result = run(model)
    assert not result['warnings'] and result['mode_review']['tasks'][0]['after'] == 3
    assert [len(images) for role, _, images in model.calls] == [8,4,8,8,8]


def test_no_evidence_no_merge_and_no_budget_no_call(run, monkeypatch):
    async def empty(*a):
        return []
    monkeypatch.setattr('agents.mode_review.sample', empty)
    model = Model([[proposal('absorb','M5','M4')]])
    audit = run(model, quality='fast')['mode_review']['tasks'][0]
    assert len(model.calls) == 1 and audit['after'] == 5
    assert 'Insufficient frames' in audit['rounds'][0]['proposals'][0]['verdict']
    monkeypatch.setitem(config.CFG, 'max_requests', 7)
    result = run(Model([]))
    assert result['warnings'] and result['mode_review']['tasks'][0]['incomplete']
