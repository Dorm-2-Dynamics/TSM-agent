"""Exercise event review through analyze, with no video decoder or API client."""
import asyncio
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from agents import sampling
from agents.orchestrator import analyze
from core import config
from core.jobs import Stopped
from core.qwen_client import InvalidReply, Qwen
from tools.reproduce import CASES, ScriptedModel, event_rows


@pytest.fixture
def run_analysis(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path)

    def sample_frames(path, folder, start, end, fps, width):
        frames = []
        for n in range(int(end * 2)):
            frame = folder / f"{path.stem}_{n}.jpg"
            frame.write_bytes(frame.stem.encode())
            frames.append((n / 2, frame))
        return frames

    monkeypatch.setattr(sampling, "sample_frames", sample_frames)

    def run(model, strategy, count=4, **options):
        videos = [dict(id=f"source{i}", duration=ends[-1])
                  for i, (_, ends) in enumerate(CASES[:count], 1)]
        paths = {v["id"]: tmp_path / (v["id"] + ".mp4") for v in videos}
        job = dict(id="job", name="Pack the box", strategy=strategy, quality="standard", **options)
        return asyncio.run(analyze(model, paths, videos, job, lambda *_: None))

    return run


@pytest.mark.parametrize('bad_role', ['stage', 'mode', 'regroup'])
def test_third_pass_invalid_reply_keeps_second_tree_and_inspection(run_analysis, monkeypatch, bad_role):
    """Exercise both SDK attempts and continue from the last complete structure."""
    monkeypatch.delenv('TSM_OFFLINE', raising=False)
    client = Qwen()
    prompts = []
    scripted = ScriptedModel()
    attempt = 0
    async def create(**kwargs):
        prompts.append(deepcopy(kwargs['messages'][1]['content']))
        if bad_role == 'stage':
            invalid = deepcopy(scripted.fixtures['stage'])
            stages = invalid['tasks'][0]['stages']
            stages[0]['through']['V4'] = stages[1]['through']['V4'] = 'E2'
        else:
            invalid = dict(groups={}) if bad_role=='mode' else dict(tasks=[])
        return SimpleNamespace(usage=None, choices=[SimpleNamespace(
            message=SimpleNamespace(content=json.dumps(invalid)))])
    client.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    async def ask(role, data, frames=(), **kwargs):
        nonlocal attempt, scripted
        if role=='stage':
            attempt += 1
            scripted = ScriptedModel()
            scripted.fixtures['stage']['tasks'][0]['name'] = f'Candidate {attempt}'
        if attempt==3 and bad_role=='regroup' and role=='stage':
            # A proposed split into separate tasks must not overwrite the last tree.
            return dict(tasks=[dict(name='New group', description='Regroup', stages=[
                dict(name='Stage', goal='Complete', through=dict.fromkeys(ids,'E4'))])
                for ids in (['V1','V2'],['V3','V4'])])
        if (attempt==3 and role==bad_role) or (attempt==4 and role=='stage'):
            return await client.ask(role,data,frames,**kwargs)
        if role=='verifier':
            return dict(warnings=[], revision=f'Revision notes for round {attempt}', reviews=[] if attempt==1 else [
                dict(video='V1',start=0,end=2,reason='Check the boundary.')])
        if role=='inspect':
            return dict(finding='The condition was met earlier.', revision='', boundaries=[dict(stage='S1',end=0.8)])
        return await scripted.ask(role,data,frames,**kwargs)

    result = run_analysis(SimpleNamespace(ask=ask,usage={}), 'full')
    assert len(prompts)==2 and 'validation failed' in prompts[1][-1]['text']
    if bad_role=='stage':
        assert 'through.V4' in prompts[1][-1]['text'] and 'repeats' in prompts[1][-1]['text']
    task, = result['tasks']
    assert task['name']=='Candidate 2'
    assert result['reviews'][0]['changed']==['S1']
    assert task['stages'][0]['modes'][0]['segments'][0]['end']==0.8
    assert {r['mode_id'] for r in result['recursion'] if r['decision']=='split'}=={'M2','M3'}
    assert any('kept the structure from round 2' in w for w in result['warnings'])
    assert 'Revision notes for round 2' in result['warnings']
    assert result['global_review']['tasks'][0]['after']==8


@pytest.mark.parametrize('fault', [Stopped, asyncio.CancelledError, InvalidReply])
def test_no_structure_fallback_on_stop_or_invalid_initial_plan(run_analysis, fault):
    scripted = ScriptedModel()
    async def ask(role, data, frames=(), **kwargs):
        if role=='stage' and (data['feedback'] or fault is InvalidReply):
            raise fault('Incomplete')
        if role=='verifier':
            return dict(warnings=[], reviews=[], revision='Revision required.')
        return await scripted.ask(role,data,frames,**kwargs)
    with pytest.raises(fault):
        run_analysis(SimpleNamespace(ask=ask,usage={}), 'full')


@pytest.mark.parametrize('bad_role', ['verifier','inspect','labels'])
def test_optional_review_invalid_reply_preserves_tree(run_analysis, bad_role):
    scripted = ScriptedModel()
    async def ask(role, data, frames=(), **kwargs):
        if role==bad_role:
            raise InvalidReply('Malformed response')
        if role=='verifier' and bad_role=='inspect':
            return dict(warnings=[], revision='', reviews=[dict(video='V1',start=0,end=2)])
        return await scripted.ask(role,data,frames,**kwargs)
    result = run_analysis(SimpleNamespace(ask=ask,usage={}), 'full')
    assert any('Malformed response' in w for w in result['warnings'])
    assert result['global_review']['tasks'][0]['after']==8
    assert result['reviews']==[]


def test_revision_does_not_spend_the_budget_needed_for_a_comparable_tree(run_analysis,monkeypatch):
    # At the verifier 12 calls have been used. There is room for another
    # top-level pass but not for its branches, verification and final reviews.
    monkeypatch.setitem(config.CFG,'max_requests',24)
    model = ScriptedModel()
    model.fixtures['verifier']['revision'] = 'Consider an alternative segmentation.'
    model.count = 0
    original = model.ask
    async def count_calls(*args,**kwargs):
        model.count += 1
        return await original(*args,**kwargs)
    model.ask = count_calls
    result = run_analysis(model,'full')
    assert any('same scale' in w for w in result['warnings'])
    assert 'Consider an alternative segmentation.' in result['warnings']
    assert model.count==21 and 'global_check' in model.trace
    assert result['global_review']['tasks'][0]['after']==8


@pytest.mark.parametrize("strategy", ["full", "lite"])
def test_reviewed_sequence_reaches_each_downstream_role(run_analysis, strategy):
    model = ScriptedModel()
    result = run_analysis(model, strategy)
    trace = model.trace
    assert set(list(trace)[:4]) == {f"observer_V{i}" for i in range(1, 5)}
    assert list(trace)[4:7] == ["event_review", "stage", "mode"]
    if strategy == "full":
        branches = list(trace)[7:11]
        assert sorted(branches) == ["submode_M2", "submode_M3", "substage_M2", "substage_M3"]
        assert list(trace)[11:] == ["verifier","labels","split_review","mode_review","mode_profile","global_candidates",
                                   "dynamics_reviewer","progress_reviewer","global_check","global_candidates_next"]
        final = trace["mode_review"]
        assert final["data"]["modes"] and final["data"]["paths"]
        assert set(final["data"]["observations"]) == {"V1", "V2", "V3", "V4"}
        assert "source1" not in str(final["data"])
        assert final["frames"] and not final["reply"]["proposals"]
        mapping = result["global_review"]["mapping"]
        assert mapping["M4"] == mapping["M5"]
        assert mapping["SubM1"]["dynamics_id"] == mapping["SubM4"]["dynamics_id"]
        assert mapping["SubM1"]["node_id"] != mapping["SubM4"]["node_id"]
        assert not trace["global_candidates_next"]["reply"]["groups"]
        originals = {f["sha256"] for tag, record in trace.items() if tag.startswith("observer_")
                     for f in record["frames"]}
        assert all(f["sha256"] in originals for f in final["frames"])
    else:
        assert len(trace) == 7

    review = trace["event_review"]
    raw = trace["observer_V1"]["reply"]["events"]
    request = review["data"]["trajectories"]
    assert set(request) == {"V1", "V2", "V3", "V4"}
    assert request["V1"]["duration"] == 4
    assert request["V1"]["events"] == {f"E{i}": e for i, e in enumerate(raw, 1)}
    assert {f["label"].split()[0] for f in review["frames"]} == set(request)
    for frame in review["frames"]:
        alias, key, stamp = frame["label"].split()
        event = request[alias]["events"][key]
        assert stamp.endswith("s") and event["start"] <= float(stamp[:-1]) < event["end"]
    assert result["event_review"]["frame_count"] == len(review["frames"])
    audit = result["event_review"]["trajectories"]
    assert audit["V1"]["original"] == raw
    assert (audit["V1"]["before_count"], audit["V1"]["after_count"]) == (5, 4)
    assert len(audit["V1"]["edits"]) == 1 and audit["V1"]["reason"]
    assert all(not audit[v]["edits"] for v in ("V2", "V3", "V4"))
    for i, case in enumerate(CASES, 1):
        assert result["events"][f"source{i}"] == event_rows(*case)

    corrected = event_rows(*CASES[0])
    for role in ("stage", "mode"):
        sequence = trace[role]["data"]["observations"]["V1"]
        assert list(sequence) == ["E1", "E2", "E3", "E4"]
        assert [e["action"] for e in sequence.values()] == [e["action"] for e in corrected]
        assert all("start" not in e and "end" not in e for e in sequence.values())
        assert all(f["label"] != "V1 E5" for f in trace[role]["frames"])
    assert trace["mode"]["data"]["stages"]["S2"]["spans"]["V1"] == ["E2", "E3"]
    if strategy == "full":
        for parent, members in (("M2", ["V1", "V2"]), ("M3", ["V3", "V4"])):
            assert branches.index("substage_"+parent) < branches.index("submode_"+parent)
            allowed = {v: ["E2", "E3"] for v in members}
            for role in ("substage", "submode"):
                call = trace[f"{role}_{parent}"]
                data = call["data"]
                assert data["depth"] == 2
                assert data["parent"]["events"] == allowed
                assert data["observations"] == {
                    v: {k: trace["stage"]["data"]["observations"][v][k] for k in keys}
                    for v, keys in allowed.items()}
                # A valid label alone cannot prove the JPEG came from this branch.
                assert call["frames"]
                for frame in call["frames"]:
                    alias, key = frame["label"].split()
                    assert key in allowed[alias]
                    raw_frames = trace["observer_"+alias]["frames"]
                    event = result["events"][result["aliases"][alias]][int(key[1:])-1]
                    assert frame["sha256"] in {f["sha256"] for f in raw_frames
                        if event["start"] <= float(f["label"].split()[1][:-1]) < event["end"]}
            rows = trace["submode_"+parent]["data"]["stages"]
            assert list(rows) == ["S1", "S2"]
            assert rows["S1"]["spans"] == {v: ["E2"] for v in members}
            assert rows["S2"]["spans"] == {v: ["E3"] for v in members}
        assert result["max_depth"] == config.CFG["max_depth"]
        assert {r["mode_id"] for r in result["recursion"] if r["decision"] == "split"} == {"M2", "M3"}
        assert trace["verifier"]["data"]["observations"]["V1"]["events"] == corrected
        first = trace["labels"]["data"][0]["evidence"][0]
        assert first["video"] == "V1"
        assert first["events"] == [dict(corrected[1], id="E2", partial=False)]


@pytest.mark.parametrize("strategy,count", [("lite", 1), ("full", 1), ("baseline", 2)])
def test_no_cross_video_review_for_single_or_baseline(run_analysis, strategy, count):
    calls = []

    async def ask(role, data, frames=(), *, validate=None, **kwargs):
        calls.append(role)
        ids = [f"V{i}" for i in range(1, count + 1)]
        mode = dict(name="Insert", description="Insert in sequence.", ids=ids)
        stage = dict(name="Pack the box", goal="Fill the box.")
        if role == "observer":
            answer = dict(task="Pack the box", events=event_rows(*CASES[0]))
        elif role in ("stage", "baseline"):
            if role == "baseline":
                stage.update(ends=data["durations"], modes=[mode])
            else:
                stage.update(through={"V1": "E4"})
            answer = dict(tasks=[dict(name="Task", description="Pack the box", stages=[stage])])
        elif role == "mode":
            answer = dict(groups={"S1": [mode]})
        elif role == "substage":
            assert data["parent"]["id"] == "M1"
            answer = dict(decision="stop", reason="No distinct subgoals are visible.", stages=[])
        elif role == "split_review":
            answer = dict(summary="All changes in progress are accounted for.",proposals=[])
        else:
            assert role == "verifier"
            answer = dict(reviews=[], warnings=[], revision="")
        if validate:
            validate(answer)
        return answer

    result = run_analysis(SimpleNamespace(usage={}, ask=ask), strategy, count)
    expected = ["baseline"] if strategy == "baseline" else ["observer", "stage", "mode"]
    if strategy == "full":
        expected += ["substage", "verifier", "split_review"]
        assert result["recursion"][0]["decision"] == "stop"
        assert result["recursion"][0]["reason"] == "No distinct subgoals are visible."
    assert calls == expected


@pytest.mark.parametrize("limit", [1, 2, 3, 8])
def test_single_video_recurses_with_original_ids_and_local_groups(run_analysis, limit):
    # Peel away one event per level. All single-member modes are determined
    # locally, but the next multi-event branch still needs a substage request.
    depths, reviews = [], []
    events = event_rows(*CASES[0])

    async def ask(role, data, frames=(), *, validate=None, **kwargs):
        if role == "observer":
            answer = dict(task="Pack the box", events=events)
        elif role == "stage":
            answer = dict(tasks=[dict(name="Pack the box", description="Pack the colored blocks into the box.", stages=[
                dict(name="Pack the box", goal="Fill the box.", through={"V1": "E4"})])])
        elif role == "mode":
            answer = dict(groups={"S1": [dict(name="Load in sequence", description="Blue first, then orange", ids=["V1"])]})
        elif role == "substage":
            depth = data["depth"]
            depths.append(depth)
            first = depth - 1
            keys = [f"E{i}" for i in range(first, 5)]
            assert data["parent"]["events"] == {"V1": keys}
            assert list(data["observations"]["V1"]) == keys
            assert frames and all(label.split()[1] in keys for label, _ in frames)
            answer = dict(decision="split", reason="Finish the current operation before starting the next one.", stages=[
                dict(name=events[first-1]["action"], goal=events[first-1]["after"],
                     through={"V1": keys[0]}),
                dict(name="Finish the remaining steps", goal="Close the lid.", through={"V1": "E4"})])
        elif role == "verifier":
            answer = dict(reviews=[], warnings=[], revision="")
        elif role == "split_review":
            answer = dict(summary="All changes in progress are accounted for.",proposals=[])
        elif role == "mode_review":
            assert frames and data["observations"] and data["paths"] and data["modes"]
            reviews.append(role)
            answer = dict(proposals=[], summary="Each segment ends with a distinct visible state change. Keep the boundaries.")
        elif role == "mode_profile":
            answer = dict(profiles={m:dict(progress_before='Before',progress_after='After',functional_goal='Action',
                dynamics='Visible change',prerequisites=[],effects=[],constraints=[],remaining_goals=[],uncertainty='')
                for m in data['requested']})
        elif role == "global_candidates":
            answer = dict(groups=[], summary="Both progress and movement differ.")
        else:
            assert role == "labels"
            answer = dict(fixes=[])
        if validate:
            validate(answer)
        return answer

    result = run_analysis(SimpleNamespace(usage={}, ask=ask), "full", 1, max_depth=limit)
    assert result["max_depth"] == limit
    assert depths == list(range(2, min(4, limit) + 1))
    assert reviews == (["mode_review"] if depths else [])
    mode = result["tasks"][0]["stages"][0]["modes"][0]
    for depth in depths:
        left, right = mode["stages"]
        first = left["modes"][0]
        assert first["stages"] == []
        segment = first["segments"][0]
        assert (segment["start"], segment["end"]) == (depth-2, depth-1)
        mode = right["modes"][0]
    assert not mode["stages"]
    assert mode["segments"][0]["start"] == len(depths)
    assert mode["segments"][0]["end"] == 4


def test_mixed_groups_use_reviewed_captures_without_repeating_review(run_analysis):
    # Both groups still contain multiple videos, so cardinality alone cannot skip re-review.
    scripted = ScriptedModel()
    calls = []
    stage_actions = []

    async def ask(role, data, frames=(), *, validate=None, **kwargs):
        calls.append(role)
        if role in ("observer", "event_review"):
            return await scripted.ask(role, data, frames, validate=validate, **kwargs)
        obs = data["observations"]
        if role == "stage":
            stage_actions.append(obs["V1"]["E2"]["action"])
            groups = [["V1", "V2"], ["V3", "V4"]] if len(obs) == 4 else [list(obs)]
            answer = dict(tasks=[dict(name="Insert", description="Pack the box", stages=[
                dict(name="Slide into the slot", goal="Fill the box.", through=dict.fromkeys(group, "E4"))])
                for group in groups])
        else:
            assert role == "mode"
            answer = dict(groups={"S1": [dict(name="Pack the box", description="Insert", ids=list(obs))]})
        if validate:
            validate(answer)
        return answer

    result = run_analysis(SimpleNamespace(usage={}, ask=ask), "lite")
    assert calls == ["observer"] * 4 + ["event_review", "stage", "stage", "mode", "stage", "mode"]
    assert stage_actions == ["Blue block moves right into its slot", "Blue block moves right into its slot", "Orange block moves right into its slot"]
    assert result["events"]["source1"] == event_rows(*CASES[0])
    assert result["event_review"]["trajectories"]["V1"]["before_count"] == 5
