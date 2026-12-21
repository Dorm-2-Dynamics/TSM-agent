"""Publish a TSM run as an offline report and machine-readable data."""

from __future__ import annotations

import csv
import io
import json
import math
import os
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

from core.qwen_client import public_usage
from tools import media
from tools.flow_data import shared_mapping


_SHARED_FIELDS = ("node_id", "dynamics_id", "name", "description")
_SHARED_HEADERS = ["Global node ID", "Dynamics class ID", "Shared name", "Shared description"]


def _shared_columns(node):
    return [node.get("shared", {}).get(field, "") for field in _SHARED_FIELDS]


def _write(path: Path, text: str) -> None:
    """Keep a previous download readable until its replacement is complete."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(text.encode("utf-8"))
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _safe_cell(value):
    # Model text and uploaded filenames are untrusted spreadsheet input.
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@", "\uff1d", "\uff0b", "\uff0d", "\uff20")):
        return "'" + value
    return value


def _csv(path: Path, headers: list, records) -> None:
    text = io.StringIO(newline="")
    writer = csv.writer(text)
    writer.writerow(headers)
    for record in records:
        writer.writerow(map(_safe_cell, record))
    _write(path, "\ufeff" + text.getvalue())


def _source_url(source: Path, base: Path) -> str:
    if media.is_upload(source):
        return ""
    try:
        relative = os.path.relpath(source.resolve(), base.resolve())
    except ValueError:  # Different Windows drive letters.
        return source.resolve().as_uri()
    return quote(Path(relative).as_posix(), safe="/")


def _index(result, clips):
    """Flatten every occurrence, keeping the complete ancestor chain for filtering."""
    videos = {video["id"]: i for i, video in enumerate(result["videos"])}
    mapping = shared_mapping(result)
    nodes, rows, modes = [], [], []
    frames = defaultdict(dict)

    def add(kind, obj, parent, ordinal, desc):
        i = len(nodes)
        code = f"{kind}{ordinal:02d}"
        if parent is not None:
            nodes[parent]["children"].append(i)
            code = nodes[parent]["code"] + "/" + code
        nodes.append(dict(kind=kind, code=code, id=obj["id"], name=obj["name"],
                          desc=obj.get(desc, ""), children=[], count=0))
        return i

    def walk(stages, ancestors):
        for si, stage in enumerate(stages, 1):
            s = add("S", stage, ancestors[-1], si, "goal")
            seen = set()
            for mi, mode in enumerate(stage["modes"], 1):
                m = add("M", mode, s, mi, "description")
                if mode["id"] in mapping:
                    nodes[m]["shared"] = {k: mapping[mode["id"]][k] for k in _SHARED_FIELDS}
                chain = ancestors + [s, m]
                code = nodes[m]["code"]
                members = set()
                duration = 0
                uncertain = 0
                for occurrence, segment in enumerate(mode["segments"], 1):
                    vid = videos[segment["video_id"]]
                    members.add(vid)
                    start, end = float(segment["start"]), float(segment["end"])
                    if not (0 <= start < end and math.isfinite(end)):
                        raise ValueError(f"Invalid segment timestamps for {code}.")
                    duration += end - start
                    uncertain += bool(segment.get("uncertain"))
                    # Never put model output or user-provided filenames in a destination path.
                    clip = ""
                    if clips:
                        clip = (f"clips/{code}/V{vid+1:02d}_{occurrence:03d}_"
                                f"{round(start*1000)}-{round(end*1000)}.mp4")
                    evidence = []
                    for at in sorted(set(map(float, segment.get("evidence", [])))):
                        if not math.isfinite(at) or at < 0:
                            raise ValueError(f"Invalid evidence timestamp for {code}.")
                        path = f"keyframes/V{vid+1:02d}/{round(at*1_000_000):012d}.jpg"
                        frames[vid][at] = path
                        evidence.append(dict(time=at, path=path))
                    rows.append(dict(chain=chain, video=vid, start=start, end=end, clip=clip,
                                     evidence=evidence, reason=segment.get("reason", ""),
                                     uncertain=bool(segment.get("uncertain"))))
                seen.update(members)
                nodes[m]["count"] = len(members)
                modes.append([code, (len(chain)-1)//2, nodes[chain[0]]["id"],
                              nodes[ancestors[-1]]["id"] if len(ancestors) > 1 else "",
                              stage["id"], stage["name"], mode["id"], mode["name"],
                              mode.get("description", ""), len(members), len(mode["segments"]),
                              round(duration, 6), uncertain,
                              " | ".join(result["videos"][v]["name"] for v in sorted(members))])
                walk(mode.get("stages", []), chain)
            nodes[s]["count"] = len(seen)

    for i, task in enumerate(result["tasks"], 1):
        root = add("T", task, None, i, "description")
        nodes[root]["count"] = len(task["video_ids"])
        walk(task["stages"], [root])
    rows.sort(key=lambda r: (r["video"], len(r["chain"]), r["start"]))
    if any("shared" in n for n in nodes):
        for row, node in zip(modes, (n for n in nodes if n["kind"] == "M"), strict=True):
            row.extend(_shared_columns(node))
    return nodes, rows, modes, frames


def _tables(out, videos, nodes, rows, modes):
    segments, evidence = [], []
    extra = _SHARED_HEADERS if any("shared" in n for n in nodes) else []
    for row in rows:
        chain = row["chain"]
        task, stage, mode = (nodes[i] for i in (chain[0], chain[-2], chain[-1]))
        video = videos[row["video"]]
        segments.append([
            mode["code"], (len(chain)-1)//2, task["id"], task["name"], stage["id"],
            stage["name"], mode["id"], mode["name"], video["id"], video["name"],
            row["start"], row["end"], round(row["end"] - row["start"], 6),
            "Yes" if row["uncertain"] else "No", row["reason"],
            " | ".join(str(f["time"]) for f in row["evidence"]), row["clip"],
        ])
        evidence.append(dict(task_id=task["id"], stage_id=stage["id"], mode_id=mode["id"],
                             video_id=video["id"], **{k: row[k] for k in
                             ("start", "end", "evidence", "reason", "uncertain", "clip")}))
        if extra:
            segments[-1].extend(_shared_columns(mode))
        if shared := mode.get("shared"):
            evidence[-1].update(shared)
    _csv(out / "segments.csv", [
        "Hierarchy path", "Depth", "Task ID", "Task", "Stage ID", "Stage", "Mode ID", "Mode", "Video ID",
        "Video", "Start (s)", "End (s)", "Duration (s)", "Needs review", "Rationale",
        "Evidence timestamps (s)", "Clip path",
    ] + extra, segments)
    _csv(out / "modes.csv", [
        "Hierarchy path", "Depth", "Task ID", "Parent mode ID", "Stage ID", "Stage", "Mode ID", "Mode",
        "Mode description", "Video count", "Segment count", "Total duration (s)", "Segments needing review", "Videos",
    ] + extra, modes)
    return evidence


def publish_tables(out, result, nodes, rows, modes):
    """Keep tree rows, evidence and the review in sync on refresh as well as export."""
    evidence = _tables(out, result["videos"], nodes, rows, modes)
    _write(out / "evidence.json", json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False))
    for review in ("event_review", "split_review", "mode_review", "global_review"):
        if review in result:
            _write(out / f"{review}.json", json.dumps(result[review], ensure_ascii=False,
                                                      indent=2, allow_nan=False))


def _assets(out, sources, frames, rows, progress):
    def capture(pair):
        vid, times = pair
        targets = [(t, out / p) for t, p in sorted(times.items()) if not (out / p).is_file()]
        if targets:
            media.thumbnails(sources[vid], targets, width=480)

    def cut(row):
        dest = out / row["clip"]
        if not dest.is_file() or not dest.stat().st_size:
            media.export_clip(sources[row["video"]], dest, row["start"], row["end"])

    # Create the shared keyframe tree before parallel decoders start on Windows.
    for folder in sorted({(out / name).parent for times in frames.values() for name in times.values()}):
        folder.mkdir(parents=True, exist_ok=True)
    # One decoder per video for all its evidence, including reused parent/child frames.
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(capture, frames.items()))
        work = [r for r in rows if r["clip"]]
        # Create shared parent directories before the encoders start. On Windows,
        # concurrent creation of the same nested path can temporarily fail.
        for folder in sorted({(out / row["clip"]).parent for row in work}):
            folder.mkdir(parents=True, exist_ok=True)
        if progress and work:
            progress(0, len(work))
        for n, _ in enumerate(pool.map(cut, work), 1):
            if progress:
                progress(n, len(work))


def publish_report(out: Path, result: dict, local_urls, nodes, rows) -> None:
    """Refresh the report from the published graph without re-encoding media."""
    from tools.flow import with_playback
    manifest = json.loads((out / "flow_manifest.json").read_text("utf-8"))
    graph, = manifest["levels"]
    # Each path selects the most detailed available rows for that video. Keep
    # the full rows and nodes in the payload for editors and old readers.
    payload = dict(nodes=nodes, rows=rows, videos=result["videos"], sources=local_urls,
                   paths=graph["paths"], usage=public_usage(result.get("usage") or {}),
                   **{k: result.get(k) for k in ("name", "provider", "model", "warnings", "events")})
    trajectories = (result.get("event_review") or {}).get("trajectories", {})
    skipped = {v: dict(skipped=row["skipped"], fallback=bool(row.get("fallback")))
               for v, row in trajectories.items() if row.get("skipped")}
    if skipped:
        payload["event_skipped"] = skipped
    if result.get("split_review"):
        payload["split_review"] = result["split_review"]
    if skipped or "split_review" in payload:
        payload["aliases"] = result.get("aliases", {})
    if "mode_review" in result:
        review = result["mode_review"]
        payload["review"] = dict(stale=review.get("stale"), tasks=[
            {k: task[k] for k in ("task_id", "before", "after", "stop", "rounds")}
            for task in review["tasks"]])
    if "global_review" in result:
        payload["global_review"] = dict(stale=result["global_review"].get("stale"),
                                        count=len(graph["nodes"].keys() - {"start", "end"}))
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    with media._atomic(out / "tsm_graph.svg") as tmp:
        tmp.write_bytes((out / "flows" / "overall.svg").read_bytes())
    _write(out / "report.html", with_playback(_REPORT).replace("{{DATA}}", data))


def export_bundle(result: dict, out_dir: Path, sources: dict[str, Path],
                  clips: bool = False, progress=None) -> None:
    """Export a run without modifying its inputs. Clip progress is (done, total)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    videos = result["videos"]
    locations = [Path(sources[v["id"]]) for v in videos]
    nodes, rows, modes, frames = _index(result, clips)
    _assets(out, locations, frames, rows, progress)
    publish_tables(out, result, nodes, rows, modes)
    if "usage" in result:
        result = dict(result, usage=public_usage(result["usage"] or {}))
    for name, data in (("events", result.get("events", {})), ("usage", result.get("usage", {})),
                       ("tsm", result)):
        _write(out / f"{name}.json", json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
    from tools.flow import publish
    local_urls = [_source_url(p, out) for p in locations]
    publish(out, videos, locations, local_urls, nodes, rows, result.get('name', 'Video analysis'))
    publish_report(out, result, local_urls, nodes, rows)


_REPORT = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="referrer" content="no-referrer">
<title>Video analysis report · TSM Agent</title>
<style>
*{box-sizing:border-box} [hidden]{display:none!important}
body{margin:0;background:#f4f6f8;color:#142a42;font:14px/1.6 system-ui,"Segoe UI",sans-serif;
font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
main{margin:0 auto;max-width:1560px;padding:0 4vw 60px}
header,nav,.row,footer{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
header{padding:18px 0;border-bottom:1px solid #d5dfe6}
strong{display:flex;align-items:center;gap:9px;letter-spacing:.3px}
strong svg{display:block;background:#006d66;border-radius:8px;padding:6px}
button,a{font:inherit;color:inherit;cursor:pointer;border:0;background:none;text-decoration:none}
button{padding:0;text-align:left}.link{border:1px solid #d6dfe6;background:white;
border-radius:7px;padding:5px 10px;font-size:13px;max-width:100%}
a:hover,button:hover{color:#007570;background:#eff9f8}
h1{font-size:clamp(23px,2.2vw,34px);margin:18px 0 0;line-height:1.4}
h2{font-size:18px;margin:12px 0 5px}p{margin:5px 0 12px}
small,footer,.soft{font-size:13px;color:#536b81}
#metrics{display:flex;flex-wrap:wrap;gap:8px 28px;margin:9px 0 18px}
#metrics b{margin-right:6px;font-weight:650;font-size:20px}
section,aside,details{border:1px solid #d5dfe6;border-radius:12px;background:#fff;overflow:hidden}
details{padding:10px 15px;margin-bottom:16px;background:#fff8ea;color:#794a10}
#splitReview,#review,#shared{color:#174c4a;background:#eff9f8}
#splitReview .link{display:inline-block;margin:0 6px 6px 0}
summary{cursor:pointer}.grid{display:grid;grid-template-columns:minmax(0,1.55fr) minmax(330px,1fr);gap:16px;align-items:start}
.head{padding:13px 18px;border-bottom:1px solid #e0e6ed}
.tabs{display:flex;gap:3px;border-radius:8px;background:#eef2f6;padding:3px}
.tabs button{border-radius:6px;padding:5px 11px;color:#52627a;font-weight:600}
.tabs button.active{background:white;color:#006d66;box-shadow:0 1px 3px #0002}
#graph{display:block;width:100%;height:78vh;border:0;margin-bottom:18px}
#printGraph{display:none}
#events{padding:16px 20px;max-height:480px;overflow:auto}
#events article+article{margin-top:16px}
.event{display:block;width:100%;padding:9px 0;border-bottom:1px solid #e0e6ed}
.event b{font-size:12px;color:#006d66;margin-right:8px}
aside{padding:18px}video{display:block;width:100%;max-height:305px;aspect-ratio:16/10;
background:#0f1d2b;border-radius:9px;margin:10px 0}
.tag{color:#006d66;background:#e3f5f1;font-size:12px;border-radius:6px;padding:3px 7px}
.amber{color:#915900;background:#fff0ce}#error{color:#98501e}
#frames{display:flex;gap:9px;overflow-x:auto;margin-top:10px}
#frames button{color:#446075;font-size:12px;text-align:center}
#frames img{display:block;width:109px;aspect-ratio:4/3;object-fit:contain;background:#edf2f6;border-radius:6px}
.scrub{background:#006d66;color:white;border-radius:7px;padding:5px 14px;font-size:13px}
.sheet{max-height:480px;overflow:auto}
table{width:100%;min-width:590px;border-collapse:collapse;text-align:left;font-size:13px}
th,td{padding:9px 11px;border-bottom:1px solid #e4eaf0}
th{position:sticky;top:0;background:#f8fafc;white-space:nowrap;color:#536b81;font-weight:500}
tbody tr{cursor:pointer}tbody tr:hover,tbody .current{background:#eff9f8}
.nowrap{white-space:nowrap}.accent{color:#006d66;font-weight:600}
@media(max-width:930px){.grid{grid-template-columns:minmax(0,1fr)}.sheet,#events{max-height:360px}main{padding:0 14px 40px}}
@media print{.grid{display:block}aside,nav,#graph,.head,#events{display:none!important}
#printGraph{display:block;width:100%}.sheet{display:block!important;overflow:visible;max-height:none}}
</style>
<main>
<header>
<strong><svg viewBox="0 0 24 24" width="31" height="31" fill="white"><path stroke="white" fill="none"
stroke-width="2" d="M4 12H11V5H20M11 12V19H20"/><circle cx="4" cy="12" r="3"/><circle cx="20" cy="5" r="3"/>
<circle cx="20" cy="19" r="3"/></svg>TSM Agent / Video analysis report</strong>
<nav><a class="link" href="flow.html">Open full graph</a>
<a class="link" href="tsm_graph.svg" download>Graph (SVG)</a><a class="link" href="segments.csv" download>Segments (CSV)</a>
<a class="link" href="modes.csv" download>Modes (CSV)</a><a class="link" href="tsm.json" download>Full results (JSON)</a></nav>
</header>
<h1 id="title"></h1><div id="metrics"></div>
<details id="warnings" hidden><summary></summary></details>
<details id="eventSkipped" hidden><summary>Skipped event edits</summary></details>
<details id="splitReview" hidden><summary></summary></details>
<details id="review" hidden><summary>Boundary review</summary></details>
<details id="shared" hidden><summary>Global mode review and dynamics classes</summary></details>
<iframe id="graph" src="flow.html?embed=1" title="Full TSM graph" allowfullscreen></iframe>
<img id="printGraph" src="tsm_graph.svg" alt="Full TSM graph">
<div class="grid">
<section>
<div class="row head"><div class="tabs">
<button data-tab="segments" class="active" id="count">Segments</button>
<button data-tab="events">Event log</button></div>
<span class="soft">Select a row to play its segment.</span></div>
<div class="sheet" id="segments">
<table><thead><tr><th>Stage</th><th>Mode</th><th>Video</th>
<th>Time range</th><th>Review</th><th id="clipLabel">Clip</th></tr></thead>
<tbody id="records"></tbody></table>
</div>
<div hidden id="events"></div>
</section>
<aside>
<div class="row"><b id="videoLabel"></b><span id="status" class="tag"></span></div>
<video controls playsinline id="player" preload="metadata"></video>
<p id="error" role="status" hidden></p>
<div class="row"><span class="soft" id="range"></span><button class="scrub" id="replay">Play segment</button></div>
<h2 id="heading"></h2><p id="description" class="soft"></p>
<p id="reason"></p>
<div id="frames"></div>
</aside>
</div>
<footer><span id="usage"></span><nav><a href="events.json" download>Event log</a>
<a href="evidence.json" download>Evidence index</a><a href="usage.json" download>Usage details</a></nav></footer>
</main>
<script type="application/json" id="data">{{DATA}}</script>
<script>
"use strict";
const $ = id => document.getElementById(id);
const data = JSON.parse($("data").textContent);
/* PLAYBACK */
const {nodes,videos,sources} = data;
const rows = data.paths.flat().map(i=>data.rows[i]);
const graph = $("graph");
window.addEventListener("message", e=>{
  if(e.source!==graph.contentWindow || e.origin!==location.origin || e.data?.type!=="tsm-flow-size")return;
  const h=e.data.height;
  if(Number.isFinite(h) && h>0) graph.style.height=Math.min(10000,Math.ceil(h))+"px";
});
const make = (parent, tag, text="", cls="") => {
  const el=document.createElement(tag); el.textContent=text; el.className=cls; parent.append(el); return el;
};
const time = v => {
  let n=Math.round(100*v);
  return Math.floor(n/6000)+":"+((n%6000)/100).toFixed(2).padStart(5,"0");
};
const quantity = (n, noun) => n+" "+noun+(n===1?"":"s");
const span = r => time(r.start)+" – "+time(r.end);
const stage = r => nodes[r.chain.at(-2)], mode = r => nodes[r.chain.at(-1)];
const nodeId = r => mode(r).shared?.node_id || mode(r).id;
const modeName = r => mode(r).shared ? nodeId(r)+" · "+mode(r).shared.name : mode(r).name;
const label = r => stage(r).name+" · "+modeName(r);
const usage=data.usage||{};
$("title").textContent=data.name||"Video analysis";
document.title=$("title").textContent+" · TSM";
for (const [name,value] of [
  ["video",videos.length],["task",nodes.filter(n=>n.kind==="T").length],
  ["stage",new Set(rows.map(stage)).size],["mode",data.global_review?.count??new Set(rows.map(mode)).size],
  ["leaf segment",rows.length],["to review",rows.filter(r=>r.uncertain).length]]) {
    const item=make($("metrics"),"div"); make(item,"b",value); item.append(" ");
    make(item,"small",name==="to review"||value===1?name:name+"s");
}
if(data.warnings?.length){
  $("warnings").hidden=false;
  $("warnings").querySelector("summary").textContent=quantity(data.warnings.length,"analysis note");
  for(const text of data.warnings)make($("warnings"),"p",text);
}
const videoIndex = alias => videos.findIndex(v=>v.id===data.aliases?.[alias]);
const videoName = alias => [alias,videos[videoIndex(alias)]?.name].filter(Boolean).join(" · ");
if(data.event_skipped){
  const panel=$("eventSkipped");
  panel.hidden=false;
  for(const [alias,record] of Object.entries(data.event_skipped)){
    make(panel,"strong",videoName(alias)+(record.fallback?" · Original segments kept":" · Some edits skipped"));
    for(const reason of record.skipped)make(panel,"p",reason);
  }
  const link=make(panel,"a","Download event review","link");
  link.href="event_review.json"; link.download="event_review.json";
}
function reviewMoment(parent,alias,t,label){
  // The original event may no longer exist. Seek in the current timeline by source time.
  const vid=videoIndex(alias);
  const i=rows.findIndex(r=>r.video===vid&&r.start<=t&&t<r.end);
  const el=make(parent,i<0?"span":"button",label+" "+time(t),"link");
  if(i>=0)el.onclick=()=>{openSegment(rows[i],i,false,t);player.scrollIntoView({block:"nearest"})};
}
if(data.split_review){
  const panel=$("splitReview"), audit=data.split_review;
  panel.hidden=false;
  panel.querySelector("summary").textContent="Split review · Events "+audit.before+" → "+audit.after+
    (audit.stale?" · Earlier revision":"");
  if(audit.stale)make(panel,"p",audit.stale,"amber");
  for(const round of audit.rounds){
    make(panel,"strong",round.task_id+" · Round "+round.round+" · "+quantity(round.frames,"frame")+" · Events "+
         round.before+" → "+round.after);
    make(panel,"p",round.summary);
    for(const edit of round.proposals){
      make(panel,"b",(edit.applied?"Split applied":"No split")+" · "+videoName(edit.video)+" · "+
           edit.event+" · "+span(edit));
      const decision=({split:"Reviewer recommended a split",keep:"Reviewer recommended keeping the event intact",uncertain:"Reviewer was unsure"})[edit.decision];
      make(panel,"p",[edit.reason,decision,edit.verdict].filter(Boolean).join(" · "));
      const moments=make(panel,"p");
      for(const t of edit.cuts||[])reviewMoment(moments,edit.video,t,edit.applied?"Boundary":"Proposed boundary");
      for(const frame of edit.evidence||[]){
        reviewMoment(moments,frame.video,frame.time,
          ["Evidence",frame.video,frame.event,frame.mode,frame.frame].filter(Boolean).join(" "));
      }
    }
  }
  if(audit.stop)make(panel,"p",audit.stop);
  for(const msg of audit.warnings||[])make(panel,"p",msg,"amber");
  const link=make(panel,"a","Download split review","link");
  link.href="split_review.json"; link.download="split_review.json";
}
if(data.review){
  const panel=$("review");
  panel.hidden=false;
  if(data.review.stale)make(panel,"p",data.review.stale);
  for(const task of data.review.tasks){
    make(panel,"strong",task.task_id+" · Modes across all levels "+task.before+" → "+task.after+" · "+task.stop);
    for(const round of task.rounds){
      make(panel,"p","Round "+round.round+" · "+round.summary);
      for(const edit of round.proposals){
        const label=({parallel:"Merge parallel modes",serial:"Merge adjacent segments",absorb:"Absorb dependent segment"})[edit.kind];
        make(panel,"b",(edit.applied?"Applied":"Skipped")+" · "+label+" · "+
           edit.source+" "+edit.source_name+" → "+edit.target+" "+edit.target_name+" · "+edit.videos.join(", "));
        make(panel,"p",edit.reason+" "+(edit.verdict||""));
      }
    }
  }
  const link=make(panel,"a","Download boundary review","link");
  link.href="mode_review.json"; link.download="mode_review.json";
}
if(data.global_review){
  const panel=$("shared");
  panel.hidden=false;
  if(data.global_review.stale){
    make(panel,"p","The global review is out of date. This report uses the current hierarchy. "+data.global_review.stale);
  }else{
    const groups=new Map();
    for(const r of rows){
      const m=mode(r), s=m.shared;
      if(!s)continue;
      if(!groups.has(s.node_id))groups.set(s.node_id,{info:s,codes:new Set(),videos:new Set(),parts:0});
      const group=groups.get(s.node_id);
      group.codes.add(m.id);group.videos.add(r.video);group.parts++;
    }
    make(panel,"p","Nodes at different stages of progress can share a dynamics class. Each segment keeps its place in the hierarchy. Each path follows the sequence observed in that video.");
    for(const [id,{info,codes,videos,parts}] of groups){
      make(panel,"b",id+" · "+info.name+" · Dynamics "+info.dynamics_id+" · "+quantity(videos.size,"video")+" · "+quantity(parts,"segment"));
      make(panel,"p",info.description+" · Original mode"+(codes.size===1?"":"s")+" "+[...codes].join(", "));
    }
  }
  const link=make(panel,"a","Download global mode review","link");
  link.href="global_review.json";link.download="global_review.json";
}
$("usage").textContent=[data.provider,data.model,quantity(usage.calls||0,"model call"),
  usage.input_tokens==null?"":quantity(usage.input_tokens,"input token"),
  usage.output_tokens==null?"":quantity(usage.output_tokens,"output token"),
  Number(usage.elapsed_seconds||0).toFixed(1)+" s"
].filter(Boolean).join("  ·  ");
const player=$("player");
let selection, offset=0, pending=false, initialTime=0, playbackToken=0;
function seek(t, autoplay=false){
  if(!player.hasAttribute("src"))return;
  player.currentTime=Math.max(0,t-offset);
  if(autoplay) player.play().catch(()=>{});
}
async function openSegment(r, i, autoplay=false, at=r.start) {
  const token=++playbackToken;
  player.pause(); selection=r; initialTime=at;
  $("error").hidden=true; $("replay").disabled=true;
  const v=videos[r.video], event=i<0;
  $("videoLabel").textContent=v.name;
  $("status").textContent=event?"Event":r.uncertain?"Needs review":nodeId(r);
  $("status").classList.toggle("amber",!!r.uncertain);
  $("range").textContent=span(r);
  $("heading").textContent=event?r.action:label(r);
  const shared=event?null:mode(r).shared;
  $("description").textContent=event?[r.before,r.after].filter(Boolean).join(" → "):
    [...new Set([shared&&"Dynamics "+shared.dynamics_id,shared?.description,stage(r).desc,
      shared&&"Original mode "+mode(r).id+" "+mode(r).name,mode(r).desc].filter(Boolean))].join(" · ");
  $("reason").textContent=r.reason||"";
  document.querySelectorAll("[data-row]").forEach(el=>el.classList.toggle("current",Number(el.dataset.row)===i));
  $("frames").replaceChildren();
  for(const f of r.evidence||[]){
    const btn=make($("frames"),"button"), img=make(btn,"img"); img.src=f.path; img.alt="Evidence frame";
    make(btn,"span",time(f.time));
    btn.onclick=()=>{player.pause(); if(player.hasAttribute("src"))seek(f.time); else player.poster=f.path};
  }
  // Events can start inside a clip, including a larger parent segment.
  const part=event?data.rows.find(s=>s.video===r.video&&s.clip&&s.start<=r.start&&r.end<=s.end):r;
  const src=await playbackURL(r.video,part?.clip);
  if(token!==playbackToken)return;
  offset=part?.clip?part.start:0;
  player.poster=r.evidence?.[0]?.path||part?.evidence?.[0]?.path||"";
  function unavailable(){
    $("error").textContent=!part?.clip&&!sources[r.video]?relinkHint:
      "This video could not be played. Keep the clips and source files in their original folders.";
    $("error").hidden=false; $("replay").disabled=true;
    player.removeAttribute("src"); player.load();
  }
  if(!src){unavailable();return}
  player.onerror=()=>{if(token===playbackToken&&player.hasAttribute("src"))unavailable()};
  $("replay").disabled=false;
  if(player.getAttribute("src")!==src)player.src=src;
  pending=autoplay;
  if(player.readyState>=1) seek(initialTime,autoplay);
}
player.onloadedmetadata=()=>seek(initialTime,pending);
player.ontimeupdate=()=>{
  if(!player.paused&&player.currentTime+offset>=selection.end)player.pause();
};
$("replay").onclick=()=>{if(selection)seek(selection.start,true)};
videos.forEach((v,vid)=>{
  const events=make($("events"),"article");
  make(events,"b",v.name);
  const entries=data.events?.[v.id]||[];
  for(const e of entries){
    const btn=make(events,"button","","event");
    make(btn,"b",span(e)); make(btn,"span",e.action);
    make(btn,"div",[e.before,e.after].filter(Boolean).join(" → "),"soft");
    btn.onclick=()=>openSegment({...e,video:vid},-1,true);
  }
  if(!entries.length)make(events,"p","No events recorded.","soft");
});
document.querySelectorAll("[data-tab]").forEach(btn=>btn.onclick=()=>{
  document.querySelectorAll("[data-tab]").forEach(el=>{
    el.classList.toggle("active",el===btn);
    $(el.dataset.tab).hidden=el!==btn;
  });
});
const hasClips=rows.some(r=>r.clip);
$("clipLabel").hidden=!hasClips;
$("count").textContent="Segments · "+rows.length;
rows.forEach((r,i)=>{
  const tr=make($("records"),"tr");
  tr.dataset.row=i;
  const choice=make(make(tr,"td"),"button",stage(r).name,"accent");
  choice.title="Play "+label(r);
  const cell=make(tr,"td",modeName(r));
  if(mode(r).shared)make(cell,"div","Dynamics "+mode(r).shared.dynamics_id+" · Original mode "+mode(r).id,"soft");
  make(tr,"td",videos[r.video].name);make(tr,"td",span(r),"nowrap");
  make(tr,"td",r.uncertain?"Needs review":"—","nowrap");
  if(hasClips){
    const cell=make(tr,"td");
    if(r.clip){
      const link=make(cell,"a","Download","accent nowrap");
      link.href=r.clip; link.download=""; link.onclick=e=>e.stopPropagation();
    }
  }
  tr.onclick=()=>{openSegment(r,i,true);player.scrollIntoView({block:"nearest"})};
});
if(rows.length)openSegment(rows[0],0);
else $("heading").textContent="No segments available for playback.";
</script></html>
"""
