"""Offline export tests with synthetic videos. No API or project inputs required."""

import base64
import csv
import io
import json
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

import imageio_ffmpeg
import pytest
from PIL import Image

from tools.exporter import export_bundle, publish_report
from tools.media import probe


@pytest.fixture
def workspace():
    with tempfile.TemporaryDirectory(dir=".") as folder:
        yield Path(folder)


def example():
    def segment(start, end):
        return dict(video_id="v1", start=start, end=end, evidence=[start, start],
                    reason="The position changed.", uncertain=start > 0)

    pick = dict(id="m2", name="Grasp from above", description="Approach from above.", stages=[],
                segments=[segment(0, .5), segment(1, 1.5)])
    child = dict(id="s2", name="Grasp", goal="Secure the target.", modes=[pick])
    mode = dict(id="m1", name="Move one at a time", description="Move the objects in sequence.", stages=[child],
                segments=[segment(0, 1), segment(1, 2)])
    stage = dict(id="s1", name="Move objects", goal="Move two objects.", modes=[mode])
    task = dict(id="t1", name="Transfer objects", video_ids=["v1"], stages=[stage])
    return dict(id="j1", name="Test task", model="offline", videos=[
        dict(id="v1", name="Demo – take #01.mp4", duration=2, width=160, height=96, fps=10)
    ], tasks=[task], events={"v1": [dict(start=0, end=.5, action="Grasp",
                                          before="Stationary", after="Lift")]},
        warnings=["Some segments need review."], usage=dict(calls=2, elapsed_seconds=1.3, cache_hits=0,
            input_tokens=100, output_tokens=12, by_role={"observer": 2}))


def _flow_page(out):
    html = (out / "flow.html").read_text("utf8")
    assert html.count("<script") == 2 and 'href="flows.zip"' in html
    data = html.split('<script type="application/json" id="dataset">')[1].split("</script>")[0]
    payload = json.loads(data)
    manifest = json.loads((out / "flow_manifest.json").read_text("utf8"))
    assert {k: payload[k] for k in manifest} == manifest
    return payload


def _check_flow_figures(out):
    data = _flow_page(out)
    assert [layer["depth"] for layer in data["levels"]] == [2]
    assert [layer["paths"] for layer in data["levels"]] == [[[2, 3]]]
    assert data["levels"][0]["overview"] == "flows/overall"
    assert data["levels"][0]["figures"] == ["flows/V01"]
    # Source is 10 fps. A cut at 1.0s closes the old segment at 0.9s.
    assert [i["pts"] for i in data["segments"]] == [[0, .9], [1, 1.9], [0, .4], [1, 1.4]]
    with ZipFile(out / "flows.zip") as archive:
        expected = {"flow_manifest.json"}
        assert archive.read("flow_manifest.json") == (out / "flow_manifest.json").read_bytes()
        for level, view in zip(data["levels"], data["views"], strict=True):
            assert level["overview"] == view["overview"]["src"]
            assert level["figures"] == [view["videos"][0]["src"]]
            for stem in (level["overview"], *level["figures"]):
                for suffix in (".svg", ".png"):
                    name = stem + suffix
                    expected.add(name)
                    assert archive.read(name) == (out / name).read_bytes()
                with Image.open(io.BytesIO(archive.read(stem+".png"))) as bitmap:
                    bitmap.load()
                    assert bitmap.format == "PNG" and bitmap.width > 500
                    assert bitmap.getextrema()[0][0] < bitmap.getextrema()[0][1]
                svg = ET.fromstring(archive.read(stem+".svg"))
                if stem == level["overview"]:
                    assert len(svg.findall(".//*[@data-node]")) == len(level["nodes"])
                    assert {int(e.get("data-edge")) for e in svg.findall(".//*[@data-edge]")} == set(range(3))
                    continue
                parts = svg.findall(".//*[@data-part]")
                assert [int(p.get("data-part")) for p in parts] == level["paths"][0]
                for part in parts:
                    row = data["segments"][int(part.get("data-part"))]
                    assert (out / row["clip"]).is_file()
                    images = part.findall(".//{*}image")
                    for img, field, pts in zip(images, ["first", "last"], row["pts"], strict=True):
                        href = img.get("{http://www.w3.org/1999/xlink}href")
                        assert href.startswith("data:image/jpeg;base64,")
                        assert base64.b64decode(href.split(",")[1], validate=True) == (out / row[field]).read_bytes()
                        assert f"00:{pts:05.2f}" in list(part.itertext())
        assert set(archive.namelist()) == expected


def test_export_bundle(workspace):
    result = example()
    source = workspace / result["videos"][0]["name"]
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-f", "lavfi",
                    "-i", "testsrc2=size=160x96:rate=10:duration=2", "-c:v", "libx264",
                    str(source)], check=True)
    out = workspace / "Report – test run"
    progress = []
    export_bundle(result, out, {"v1": source}, clips=True,
                  progress=lambda done, total: progress.append((done, total)))
    assert progress[-1] == (4, 4)
    assert json.loads((out / "tsm.json").read_text("utf8")) == result
    for name in ["events", "usage"]:
        assert json.loads((out / (name+".json")).read_text("utf8")) == result[name]
    frames = list(out.glob("keyframes/*/*.jpg"))
    assert len(frames) == 2  # Repeated and nested evidence shared.
    assert len(list(out.rglob("*.mp4"))) == 4
    evidence = json.loads((out / "evidence.json").read_text("utf8"))
    assert len(evidence) == 4
    for record in evidence:
        assert (out / record["evidence"][0]["path"]).is_file()
        assert probe(out / record["clip"])["duration"] == pytest.approx(record["end"] - record["start"])
    with (out / "modes.csv").open(encoding="utf-8-sig", newline="") as stream:
        modes = list(csv.DictReader(stream))
    assert modes[1]["Hierarchy path"] == "T01/S01/M01/S01/M01"
    assert modes[1]["Parent mode ID"] == "m1"
    assert modes[1]["Video count"] == "1" and modes[1]["Segment count"] == "2"
    assert (out / "segments.csv").read_bytes().startswith(b"\xef\xbb\xbf")
    assert (out / "tsm_graph.svg").read_bytes() == (out / "flows/overall.svg").read_bytes()
    svg = ET.parse(out / "tsm_graph.svg")
    assert len(svg.findall(".//*[@data-node]")) == 3  # Start, repeated leaf, end.
    assert "Grasp from above" in "".join(svg.getroot().itertext())
    assert "Move one at a time" not in "".join(svg.getroot().itertext())
    html = (out / "report.html").read_text("utf8")
    assert "TSM Agent" in html and "%2301.mp4" in html and "/api/videos/" in html
    assert 'href="flow.html"' in html and 'src="flow.html?embed=1"' in html
    assert 'id="filter"' not in html and 'id="timeline"' not in html
    payload = json.loads(html.split('<script type="application/json" id="data">')[1].split("</script>")[0])
    assert payload["paths"] == [[2, 3]]
    assert len(payload["rows"]) == 4 and len(payload["nodes"]) == 5
    _check_flow_figures(out)
    assets = frames + list(out.rglob("*.mp4")) + list(out.glob("flows/frames/*.jpg"))
    stamps = [p.stat().st_mtime_ns for p in assets]
    # Updating a historical report only needs the existing graph and row data.
    (out / "report.html").write_text("old report", "utf8")
    (out / "tsm_graph.svg").write_text("old graph", "utf8")
    publish_report(out, result, payload["sources"], payload["nodes"], payload["rows"])
    assert (out / "report.html").read_text("utf8") == html
    assert (out / "tsm_graph.svg").read_bytes() == (out / "flows/overall.svg").read_bytes()
    export_bundle(result, out, {"v1": source}, clips=True)
    assert [p.stat().st_mtime_ns for p in assets] == stamps


def test_escape_generated_text(workspace):
    result = example()
    task = result["tasks"][0]
    bad = "</script><script>alert('XSS')</script> & {{DATA}}"
    result["name"] = task["name"] = result["model"] = result["provider"] = bad
    result["videos"][0]["name"] = "  =1+2.mp4"
    task["stages"][0]["modes"][0].update(stages=[], name=bad, description=bad)
    for segment in task["stages"][0]["modes"][0]["segments"]:
        segment.update(evidence=[], reason="@bad")
    export_bundle(result, workspace, {"v1": workspace / "input.mp4"})
    html = (workspace / "report.html").read_text("utf8")
    assert bad not in html and html.count("<script") == 2
    payload = json.loads(html.split('<script type="application/json" id="data">')[1].split("</script>")[0])
    assert payload["provider"] == payload["model"] == bad
    assert '$("usage").textContent=' in html
    page = _flow_page(workspace)
    assert page["name"] == page["segments"][0]["name"] == bad
    assert bad not in (workspace / "flow.html").read_text("utf8")
    assert all(not item["pts"] for item in page["segments"])
    # Inline views will be inserted into the page as SVG. Check the parsed
    # markup as well as the JSON wrapper around it.
    for figure in [page["views"][0]["overview"], *page["views"][0]["videos"]]:
        for svg in [ET.fromstring(figure["svg"]), ET.parse(workspace / (figure["src"]+".svg"))]:
            assert not svg.findall(".//{*}script")
    ET.parse(workspace / "tsm_graph.svg")
    with (workspace / "segments.csv").open(encoding="utf-8-sig", newline="") as stream:
        first = next(csv.DictReader(stream))
    assert first["Task"] == bad
    assert first["Video"].startswith("'") and first["Rationale"] == "'@bad"
    assert not first["Clip path"] and not (workspace / "clips").exists()


def test_legacy_usage_filtered_in_exports_and_refreshed_reports(workspace):
    result = example()
    result.update(provider="custom", model="demo/vision-v2")
    metrics = result["usage"]
    result["usage"] = dict(metrics, cost_cny=9876.54321, price_cny=[1, 2, 3])
    for mode in result["tasks"][0]["stages"][0]["modes"]:
        mode["stages"] = []
        for segment in mode["segments"]:
            segment["evidence"] = []

    export_bundle(result, workspace, {"v1": workspace / "input.mp4"})
    assert json.loads((workspace / "usage.json").read_text("utf8")) == metrics
    assert json.loads((workspace / "tsm.json").read_text("utf8")) == dict(result, usage=metrics)

    def check_report():
        html = (workspace / "report.html").read_text("utf8")
        assert all(s not in html for s in ("cost_cny", "price_cny", "9876.54321", "Estimated cost"))
        payload = json.loads(html.split('<script type="application/json" id="data">')[1].split("</script>")[0])
        assert payload["usage"] == metrics
        assert (payload["provider"], payload["model"]) == ("custom", "demo/vision-v2")
        return payload

    data = check_report()
    publish_report(workspace, result, data["sources"], data["nodes"], data["rows"])
    assert check_report() == data
    assert result["usage"]["cost_cny"] == 9876.54321


def test_reject_nonfinite_boundaries(workspace):
    result = example()
    result["tasks"][0]["stages"][0]["modes"][0]["segments"][0]["end"] = float("nan")
    with pytest.raises(ValueError, match="segment timestamps"):
        export_bundle(result, workspace, {"v1": workspace / "input.mp4"})


def test_one_graph_keeps_each_videos_deepest_available_path(workspace):
    # One shared mode is split twice for video A. Video B has no finer evidence.
    def mode(key, *spans, stages=()):
        return dict(id=key, name=key, stages=stages, segments=[
            dict(video_id=video, start=start, end=end) for video, start, end in spans])

    def stage(m):
        return dict(id="s"+m["id"], name="Stage", modes=[m])

    a, b = ("a", 0, 3), ("b", 0, 3)
    refined = mode("ab", ("a", 0, 2), stages=[
        stage(mode("a1", ("a", 0, 1))), stage(mode("a2", ("a", 1, 2)))])
    shared = mode("shared", a, b, stages=[
        stage(refined), stage(mode("a3", ("a", 2, 3)))])
    finish = mode("finish", ("a", 3, 4), ("b", 3, 4))
    task = dict(id="t", name="Operation", video_ids=["a", "b"], stages=[stage(shared), stage(finish)])
    videos = [dict(id=v, name=v, duration=4, width=160, height=96) for v in task["video_ids"]]
    sources = {v: workspace / (v+".mp4") for v in task["video_ids"]}
    export_bundle(dict(name="Path", videos=videos, tasks=[task]), workspace, sources)
    page = _flow_page(workspace)
    graph, = page["levels"]
    views, = page["views"]
    paths = graph["paths"]
    assert [[page["segments"][i]["code"] for i in path] for path in paths] == [
        ["a1", "a2", "a3", "finish"], ["shared", "finish"]]
    assert len(graph["nodes"]) == 7  # Five modes plus start and end.
    assert len(ET.fromstring(views["overview"]["svg"]).findall(".//*[@data-node]")) == 7
    for view, path in zip(views["videos"], paths, strict=True):
        parts = ET.fromstring(view["svg"]).findall(".//*[@data-part]")
        assert [int(p.get("data-part")) for p in parts] == path
    report = (workspace / "report.html").read_text("utf8")
    data = json.loads(report.split('<script type="application/json" id="data">')[1].split("</script>")[0])
    assert data["paths"] == paths
    assert "6 leaf segments" in (workspace / "tsm_graph.svg").read_text("utf8")
    assert not list((workspace / "flows").glob("*_L*"))
