"""Offline checks for model-proposed TSM partitions and editable time intervals."""

from copy import deepcopy

import pytest

from core import tree


def mode(name, *ids, stages=None):
    return dict(name=name, description=f"Using {name}", ids=list(ids), stages=stages or [])


def stage(name, ends, children=None):
    return dict(name=name, goal=f"Complete {name}", ends=ends,
                modes=[mode("Default", *ends, stages=children)])


@pytest.fixture
def proposal(monkeypatch):
    monkeypatch.setitem(tree.CFG, "max_depth", 4)
    plan = dict(tasks=[
        dict(name="Move objects", description="Put the object in the box.", stages=[
            stage("Retrieve", {"A": 4, "B": 6}),
            stage("Place", {"A": 9.9, "B": 12.1}),
        ]),
        dict(name="Reset", description="Return to the initial position.", stages=[stage("Return to start", {"C": 4})]),
    ])
    groups = dict(S1=[mode("Left side", "A"), mode("Right side", "B")],
                  S2=[mode("Shared strategy", "A", "B")], S3=[mode("direct return", "C")])
    children = {
        "M1": [stage("Approach", {"A": 1}), stage("Pick up", {"A": 4}, [
            stage("Grasp", {"A": 3}), stage("Lift", {"A": 4}),
        ])],
        "M3": [stage("Transfer", {"A": 7, "B": 9}, [
            stage("Move", {"A": 6, "B": 8}), stage("Align", {"A": 7, "B": 9}),
        ]), stage("Release", {"A": 10, "B": 12})],
    }
    events = {
        "A": [dict(start=0, end=3, action="Grip"),
              dict(start=3, end=4, action="Pick up", uncertain=True),
              dict(start=4, end=10, action="Place in the box")],
        "B": [], "C": [],
    }
    return dict(plan=plan, groups=groups, children=children,
                durations={"A": 10, "B": 12, "C": 4},
                evidence={"A": list(range(11)), "B": [1, 5, 9], "C": []}, events=events)


def by_name(tasks, video):
    return {s["name"]: seg for task in tasks for s, _, seg in tree.walk(task["stages"])
            if seg["video_id"] == video}


def test_build_multiple_tasks_with_asymmetric_modes(proposal):
    tasks = tree.make_tree(**proposal)
    assert [t["video_ids"] for t in tasks] == [["A", "B"], ["C"]]
    assert [s["id"] for t in tasks for s in t["stages"]] == ["S1", "S2", "S3"]
    assert [m["id"] for s in tasks[0]["stages"] for m in s["modes"]] == ["M1", "M2", "M3"]
    a, b = by_name(tasks, "A"), by_name(tasks, "B")
    assert "Grasp" in a and "Grasp" not in b
    assert a["Retrieve"]["reason"] == "Grip → Pick up"
    assert a["Retrieve"]["uncertain"] and not a["Place"]["uncertain"]
    assert a["Retrieve"]["evidence"] == [0, 2, 3]  # The right endpoint belongs to the next stage.
    assert a["Place"]["evidence"] == [4, 7, 9]
    assert a["Place"]["end"] == 10 and b["Place"]["end"] == 12
    assert b["Move"]["uncertain"] and b["Move"]["evidence"] == []
    assert by_name(tasks, "C")["Return to start"]["reason"] == "Using direct return"


def test_optional_stage_only_advances_member_videos():
    stages = [stage("Preparation", {"A": 3}), stage("Shared goal", {"A": 8, "B": 7})]
    assert tree.stage_ranges(stages, {"A": (2, 8), "B": (4, 7)}) == [
        {"A": (2, 3)}, {"A": (3, 8), "B": (4, 7)},
    ]


@pytest.mark.parametrize("ends", [
    {"A": float("nan")}, {"A": float("inf")}, {"A": -1},
    {"A": 3}, {"A": 11}, {"Z": 10}, {},
])
def test_reject_invalid_endpoints(proposal, ends):
    proposal["plan"]["tasks"][0]["stages"][1]["ends"] = {"B": 12, **ends} if ends else {}
    with pytest.raises(ValueError):
        tree.make_tree(**proposal)


def test_disjoint_task_membership(proposal):
    second = proposal["plan"]["tasks"].pop()
    with pytest.raises(ValueError, match="Not all videos"):
        tree.make_tree(**proposal)
    second["stages"][0]["ends"]["A"] = 10
    proposal["plan"]["tasks"].append(second)
    with pytest.raises(ValueError, match="duplicate"):
        tree.make_tree(**proposal)


@pytest.mark.parametrize("ids", [(), ("B",), ("A", "A"), ("A", "C"), ("A", "B", "C")])
def test_modes_must_partition_each_stage_exactly_once(proposal, ids):
    proposal["groups"]["S2"] = [mode("Strategy", *ids)]
    with pytest.raises(ValueError):
        tree.make_tree(**proposal)


def test_child_membership_depth_and_arity(proposal, monkeypatch):
    monkeypatch.setitem(tree.CFG, "max_depth", 2)
    with pytest.raises(ValueError, match="maximum depth"):
        tree.make_tree(**proposal)
    monkeypatch.setitem(tree.CFG, "max_depth", 4)
    children = proposal["children"]["M1"]
    children[0]["ends"]["B"] = 2
    with pytest.raises(ValueError, match="current branch"):
        tree.make_tree(**proposal)
    children.pop(0)
    with pytest.raises(ValueError, match="two subgoals"):
        tree.make_tree(**proposal)


def test_move_boundary_propagates_only_to_touching_descendants(proposal):
    tasks = tree.make_tree(**proposal)
    before = deepcopy(tasks)
    tree.move_boundary(tasks, "A", "S1", 5.25)
    a = by_name(tasks, "A")
    for name in ("Retrieve", "Pick up", "Lift"):
        assert a[name]["end"] == 5.25 and a[name]["edited"]
    for name in ("Place", "Transfer", "Move"):
        assert a[name]["start"] == 5.25 and a[name]["edited"]
    for name in ("Approach", "Grasp", "Align", "Release"):
        assert a[name] == by_name(before, "A")[name]
    assert all(seg["evidence"] and all(seg["start"] <= t < seg["end"] for t in seg["evidence"])
               for seg in a.values())
    for video in ("B", "C"):
        assert by_name(tasks, video) == by_name(before, video)


def test_automated_nested_change_does_not_move_parent(proposal):
    tasks = tree.make_tree(**proposal)
    stages = tasks[0]["stages"]
    sub_id = next(s["id"] for s, _, _ in tree.walk(stages) if s["name"] == "Grasp")
    tree.move_boundary(tasks, "A", sub_id, 2.5, manual=False)
    a = by_name(tasks, "A")
    assert a["Grasp"]["end"] == a["Lift"]["start"] == 2.5
    assert (a["Pick up"]["start"], a["Pick up"]["end"]) == (1, 4)
    assert not any(seg.get("edited") for seg in a.values())


@pytest.mark.parametrize("video,stage_id,end", [
    ("A", "S1", 2.9), ("A", "S1", 6.1), ("A", "S1", float("nan")),
    ("A", "S2", 9), ("B", "S3", 3), ("Z", "S1", 5), ("A", "S99", 5),
])
def test_rejected_moves_are_atomic(proposal, video, stage_id, end):
    tasks = tree.make_tree(**proposal)
    before = deepcopy(tasks)
    with pytest.raises(ValueError):
        tree.move_boundary(tasks, video, stage_id, end)
    assert tasks == before
