"""Synthetic review records need neither source media nor a live model."""
from copy import deepcopy
import json

from tools.exporter import export_bundle


def example():
    videos = [dict(id=v, name=v + ".mp4", duration=2, width=160, height=96)
              for v in ("a", "b")]
    parts = [dict(video_id=v, start=s, end=e) for v, s, e in
             (("a", 0, 1), ("a", 1, 2), ("b", 0, 2))]
    mode = dict(id="M1", name="Action", segments=parts)
    task = dict(id="T1", name="Task", video_ids=["a", "b"],
                stages=[dict(id="S1", name="Stage", modes=[mode])])
    return dict(videos=videos, tasks=[task], aliases={"V1": "a", "V2": "b"})


def export(result, path):
    original = deepcopy(result)
    export_bundle(result, path, {v["id"]: path / v["name"] for v in result["videos"]})
    assert result == original
    html = (path / "report.html").read_text("utf8")
    assert html.count("<script") == 2
    return json.loads(html.split('id="data">')[1].split("</script>")[0])


def test_split_review_publishes_actual_and_rejected_cuts(tmp_path):
    result = example()
    frame = dict(video="V1", event="E1", time=1.25, frame="F5", mode="M1")
    edit = dict(video="V1", event="E1", start=0, end=2, reason="</script><script>",
                applied=True, decision="split", verdict="Confirmed", cuts=[1], evidence=[frame])
    rejected = dict(edit, video="V2", applied=False, decision="uncertain", verdict="Insufficient evidence")
    result["split_review"] = dict(
        before=2, after=3, stop="End", warnings=["Some checks were skipped."], stale="Revised",
        rounds=[dict(round=1, task_id="T1", summary="Split one segment.", frames=5,
                     before=2, after=3, proposals=[edit, rejected])])
    payload = export(result, tmp_path)
    audit = json.loads((tmp_path / "split_review.json").read_text("utf8"))
    assert audit == payload["split_review"] == result["split_review"]
    assert payload["aliases"] == result["aliases"]
    assert "event_skipped" not in payload


def test_event_skips_distinguish_ignored_edits_from_fallback(tmp_path):
    result = example()
    result["event_review"] = dict(trajectories=dict(
        V1=dict(skipped=["Boundary unchanged"], edits=[{"first": "E2"}], original=[]),
        V2=dict(skipped=["Invalid reply"], fallback=True, edits=[])))
    payload = export(result, tmp_path)
    assert payload["event_skipped"] == {
        "V1": dict(skipped=["Boundary unchanged"], fallback=False),
        "V2": dict(skipped=["Invalid reply"], fallback=True),
    }
    assert "split_review" not in payload
    assert json.loads((tmp_path / "event_review.json").read_text("utf8")) == result["event_review"]


def test_older_run_without_split_review_preserves_report_data(tmp_path):
    result = example()
    result["event_review"] = dict(trajectories=dict(V1=dict(edits=[]), V2=dict(edits=[])))
    payload = export(result, tmp_path)
    assert not {"event_skipped", "split_review", "aliases"}.intersection(payload)
    assert not (tmp_path / "split_review.json").exists()
