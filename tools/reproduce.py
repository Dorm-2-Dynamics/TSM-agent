"""Offline worked example. Only the model interface is scripted, never networked."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

import av
from PIL import Image, ImageDraw, ImageFont

from agents.orchestrator import analyze
from core.config import CFG, OUTPUT, ROOT
from core.qwen_client import empty_usage
from tools.exporter import export_bundle
from tools.media import probe

# Per-video event ends in seconds. Whole-second boundaries at 10 frames/s.
CASES = [("AB", [1, 2, 3, 4]), ("AB", [2, 4, 5, 7]),
         ("BA", [1, 3, 5, 6]), ("BA", [2, 3, 6, 8])]
NAMES = {"A": "Blue block", "B": "Orange block"}


def fixture_video(path, order, ends):
    """Four discrete test events. Draw a board and move tokens into two slots."""
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=10)
        stream.width, stream.height, stream.pix_fmt = 480, 270, "yuv420p"
        for tick in range(10 * ends[-1]):
            second = tick / 10
            im = Image.new("RGB", (480, 270), "#f4f7fc")
            d = ImageDraw.Draw(im)
            font = ImageFont.load_default(size=18)
            d.text((24, 14), "TSM   /   OFFLINE FIXTURE", fill="#1d3551", font=font)
            d.rounded_rectangle((322, 52, 454, 246), 12, fill="#e2eaf3")
            for name, y, color in (("A", 101, "#2855bd"), ("B", 197, "#b74b0a")):
                idx = order.index(name)
                begin, end = ends[idx], ends[idx + 1]
                progress = min(1, max(0, (second - begin) / (end - begin - .1)))
                x = round(87 + progress * 301)
                d.rounded_rectangle((354, y - 34, 422, y + 34), 11, outline="#91a2bd", width=2)
                d.rounded_rectangle((x-27, y-27, x+27, y+27), 8, fill=color)
                d.text((x, y), name, fill="white", font=font, anchor="mm")
            if ends[2] <= second:
                x = 322 + round(132 * (second-ends[2]) / (ends[3]-ends[2]-.1))
                d.rounded_rectangle((322, 52, max(323, x), 246), 4, fill="#117965")
            elif second < ends[0]:
                x = 322 + round(132 * second / (ends[0]-.1))
                d.line((322, 47, x, 47), fill="#117965", width=5)
            out.mux(stream.encode(av.VideoFrame.from_image(im)))
        out.mux(stream.encode())


def event_rows(order, ends):
    first, second = (NAMES[x] for x in order)
    actions = ["The green indicator appears", first+" moves right into its slot", second+" moves right into its slot", "Green lid closes"]
    states = ["Indicator off", "Both slots are ready", first+" is in its slot", "Both blocks are in place", "Lid closed"]
    return [dict(start=a, end=b, action=actions[i], before=states[i],
                 after=states[i+1], uncertain=False)
            for i, (a, b) in enumerate(zip([0]+ends, ends))]


def replies():
    ids = ["V1", "V2", "V3", "V4"]
    # V1's observer splits one continuous movement. Keep its outer boundaries
    # and recover the expected event via the same edit format as a live review.
    merged = event_rows(*CASES[0])[1]
    del merged["start"]
    review = {v: dict(reason="The events cover setup, both placements, and the closing lid.", edits=[])
              for v in ids}
    review["V1"] = dict(reason="As in V2, the blue block moves without stopping or changing its destination.", edits=[
        dict(first="E2", last="E3", reason="Both segments show the blue block moving right into the same slot in one continuous motion.",
             replacement=[merged])])

    def stage(name, goal, key, members=ids):
        return dict(name=name, goal=goal, through=dict.fromkeys(members, key))
    def mode(name, desc, members):
        return dict(name=name, description=desc, ids=members)
    fixtures = dict(
        event_review=dict(trajectories=review),
        stage=dict(tasks=[dict(name="Pack the blocks", description="Place both blocks in the box and close the lid.", stages=[
            stage("Setup", "Slots ready", "E1"), stage("Place the blocks", "Both blocks are in place", "E3"),
            stage("Close the lid", "Lid closed", "E4")])]),
        mode=dict(groups={"S1": [mode("Ready signal", "The green indicator lights up.", ids)],
                          "S2": [mode("Blue then orange", "Place the blue block first.", ids[:2]),
                                 mode("Orange then blue", "Place the orange block first.", ids[2:])],
                          "S3": [mode("Close lid quickly", "Green lid closes", ["V1","V3"]),
                                 mode("Close lid slowly", "Green lid closes", ["V2","V4"])]}),
        verifier=dict(reviews=[], warnings=[], revision=""), labels=dict(fixes=[]),
        split_review=dict(summary="Each milestone already has its own event. No further splits are needed.",proposals=[]),
        mode_review=dict(proposals=[],summary="Each placement can be verified independently. Keep both segments."),
        global_candidates=dict(groups=[
            dict(ids=["M4","M5"], reason="The lid closes in the same direction in both groups."),
            dict(ids=["SubM1","SubM4"], reason="The blue block moves right. Check whether the other slot is occupied."),
            dict(ids=["SubM2","SubM3"], reason="The orange block moves right. Check whether the other slot is occupied.")],
            summary="Compare the lid motion and the movement of each block across both placement orders."),
        global_candidates_next=dict(groups=[],summary="No other comparable processes remain."))
    # Each parent has its own two calls. The event IDs refer to the original
    # trajectory, while the stage IDs for grouping start at S1 in each branch.
    for parent, members, order in (("M2", ids[:2], "AB"), ("M3", ids[2:], "BA")):
        first, second = (NAMES[key] for key in order)
        fixtures[f"substage_{parent}"] = dict(
            decision="split", reason=f"The {first.lower()} is in place while the {second.lower()} is still outside. Each placement can be verified independently.",
            stages=[stage(f"Place {first.lower()}", first+" is in its slot", "E2", members),
                    stage(f"Place {second.lower()}", second+" is in its slot", "E3", members)])
        fixtures[f"submode_{parent}"] = dict(groups={
            "S1": [mode(f"Move {first.lower()} right", "Slide the block right into its slot.", members)],
            "S2": [mode(f"Move {second.lower()} right", "Slide the block right into its slot.", members)]})
    return fixtures


class ScriptedModel:
    """Drop-in ask interface for the example. Never constructs an API client."""
    provider = "offline"
    model_name = "offline-fixture"

    def __init__(self):
        self.usage = empty_usage()
        self.trace = {}
        self.fixtures = replies()

    async def ask(self, role, data, frames=(), *, think=False, validate=None):
        tag = role
        if role == "observer":
            # Match input duration instead of relying on completion order.
            [(i, order, cuts)] = [(i, o, c) for i, (o, c) in enumerate(CASES, 1)
                                  if c[-1] == data["end"] and data["start"] == 0]
            tag = f"observer_V{i}"
            events = event_rows(order, cuts)
            if i == 1:
                move = events[1]
                events[1:2] = [
                    dict(move, end=1.5, action="Blue block starts moving right", after="Blue block is midway to its slot"),
                    dict(move, start=1.5, action="Blue block continues right into its slot", before="Blue block is midway to its slot")]
            answer = dict(task="Pack the box", initial=events[0]["before"], final=events[-1]["after"],
                          events=events)
        elif role == "mode_profile":
            answer = dict(profiles={})
            for mid in data["requested"]:
                m = data["modes"][mid]
                v, span = next(iter(m["spans"].items()))
                records = [data["observations"][v][k] for k in span["events"]]
                answer["profiles"][mid] = dict(progress_before=records[0]["before"],
                    progress_after=records[-1]["after"], functional_goal=m["goal"],
                    dynamics=m["description"], prerequisites=[records[0]["before"]],
                    effects=[records[-1]["after"]], constraints=[], remaining_goals=[
                        e["after"] for k,e in data["observations"][v].items()
                        if int(k[1:])>int(span["events"][-1][1:])], uncertainty="")
        elif role in ("dynamics_reviewer","progress_reviewer"):
            answer = dict(checks={})
            for k, ids in data["pairs"].items():
                evidence = [label.split()[0] for label,_ in frames if label.split()[2] in ids]
                if role == "dynamics_reviewer":
                    item = dict(decision="same", reason="The same object moves continuously in the same direction.")
                elif set(ids) == {"M4","M5"}:
                    item = dict(entry="same",exit="same",context="same",
                                reason="Both slots are occupied. Closing the lid completes the task.")
                else:
                    item = dict(entry="different",exit="different",context="different",
                                reason="The other slot is occupied in only one path, so the remaining goals differ.")
                answer["checks"][k] = dict(item, evidence=evidence)
        elif role == "global_check":
            answer = dict(checks={k:dict(decision="confirm",name="Green lid closes",description="The lid closes from left to right.",
                reason="Both paths fill both slots, then close the lid in the same way and reach the same final state.") for k in data["groups"]})
        else:
            if role == "global_candidates" and role in self.trace:
                tag = "global_candidates_next"
            if role in ("substage", "submode"):
                tag = f"{role}_{data['parent']['id']}"
            answer = deepcopy(self.fixtures[tag])
        if validate:
            validate(answer)
        if tag in self.trace:
            raise ValueError("Unexpected demo call for "+tag)
        self.trace[tag] = deepcopy(dict(role=role, think=think, data=data,
            frames=[dict(label=label, sha256=sha256(p.read_bytes()).hexdigest())
                    for label, p in frames], reply=answer))
        return answer


def check(condition, why):
    if not condition:
        raise ValueError("Offline verification failed. "+why)


def verify(folder):
    graph = json.loads((folder/"flow_manifest.json").read_text("utf-8"))
    items = graph["segments"]
    check(len(items) == 20 and len(graph["levels"]) == 1, "Unexpected segment or graph count.")
    overview = graph["levels"][0]
    expected = [["M1","SubM1","SubM2","M4"],["M1","SubM1","SubM2","M5"],
                ["M1","SubM3","SubM4","M4"],["M1","SubM3","SubM4","M5"]]
    counts = defaultdict(set)
    check(len(overview["paths"]) == 4, "The full TSM graph should contain four videos.")
    for i, path in enumerate(overview["paths"]):
        rows = [items[k] for k in path]
        check([r["code"] for r in rows] == expected[i], "Unexpected mode path.")
        ends = CASES[i][1]
        check([(r["start"], r["end"]) for r in rows] == list(zip([0]+ends, ends)),
              "The boundaries differ from the reference timeline.")
        keys = ["start"]+[r["key"] for r in rows]+["end"]
        for edge in zip(keys, keys[1:]):
            counts[edge].add(i)
    edges = {(e["source"],e["target"]): e["members"] for e in overview["edges"]}
    check(edges == {k: sorted(v) for k,v in counts.items()}, "An edge has unexpected video members.")
    check(len({items[p[-1]]["node_id"] for p in overview["paths"]}) == 1, "The lid closures should share a graph node.")
    stats = dict(depth=overview['depth'], modes=len(overview["nodes"])-2,
                 transitions=len(edges)-2, paths=expected)
    check((stats["modes"], stats["transitions"]) == (6, 6), "Unexpected mode or transition count.")
    check((folder/"tsm_graph.svg").read_bytes() == (folder/"flows/overall.svg").read_bytes(),
          "The exported graph differs from the full TSM graph.")
    for r in items:
        a, b = r["start"], r["end"]
        first, last = r["pts"]
        check(abs(first-a)<1e-6 and abs(last-(b-.1))<1e-6, "Unexpected first or last frame timestamp.")
        for k in ("first", "last"):
            with Image.open(folder/r[k]) as image:
                image.verify()
        clip = probe(folder/r["clip"])
        check(abs(clip["duration"]-(b-a)) < .11 and clip["codec"]=="h264", "Unexpected clip duration or codec.")
    for name in ("flow.html","report.html","flows/overall.png","flows/overall.svg"):
        check((folder/name).stat().st_size>0, name+" is empty.")
    return dict(videos=4, clips=20, frame_images=40, levels=[stats])


async def main(out):
    check(CFG["max_depth"] >= 2 and CFG["quality"]["standard"]["fps"] == 2
          and CFG["split_review_rounds"] > 0 and CFG["mode_review_rounds"] > 0 and CFG["global_review_rounds"] >= 2
          and CFG["global_review_max_frames"] >= 24, "Run the offline demo with the default settings.")
    out.mkdir(parents=True, exist_ok=False)
    inputs, folder = out/"inputs", out/"result"
    inputs.mkdir()
    videos, sources = [], {}
    for i, (order, ends) in enumerate(CASES, 1):
        key = f"fixture{i}"
        path = inputs/f"case{i}.mp4"
        fixture_video(path, order, ends)
        sources[key] = path
        attrs = probe(path)
        videos.append(dict(id=key, name=path.name,
                      **{k:attrs[k] for k in ("duration","width","height","fps")}))
    job = dict(id="fixture", name="Packing colored blocks · Offline demo", quality="standard", strategy="full")
    mock = ScriptedModel()
    result = await analyze(mock, sources, videos, job, lambda _, msg: print(msg))
    check(result["provider"] == mock.provider and result["model"] == mock.model_name,
          "The report must identify the offline model used for this run.")
    check(not result["warnings"] and len(mock.trace)==21, "Unexpected warnings or scripted call count.")
    check(result["split_review"]["before"] == result["split_review"]["after"] == 16
          and mock.trace["split_review"]["frames"], "The split review did not cover the expected events and frames.")
    final = mock.trace["mode_review"]
    check(list(mock.trace)[-3:] == ["progress_reviewer","global_check","global_candidates_next"] and final["frames"]
          and all(final["data"].get(k) for k in ("observations", "modes", "paths")),
          "After label review, the final review should read the frames, events, modes, and observed paths.")
    report, = result["global_review"]["tasks"]
    mapping = result["global_review"]["mapping"]
    check((report["before"], report["after"], report["dynamics_count"]) == (9, 8, 6)
          and mapping["M4"] == mapping["M5"] and not report["rounds"][1]["groups"],
          "Global review should share the lid node and stop once the updated graph is stable.")
    for a,b in (("SubM1","SubM4"),("SubM2","SubM3")):
        check(mapping[a]["node_id"]!=mapping[b]["node_id"]
              and mapping[a]["dynamics_id"]==mapping[b]["dynamics_id"], "Operations at different stages of progress were merged.")
    splits = [r["mode_id"] for r in result["recursion"] if r["decision"] == "split"]
    check(sorted(splits) == ["M2", "M3"], "Only the two placement branches should split further.")
    audit = result["event_review"]["trajectories"]
    check(audit["V1"]["original"] == mock.trace["observer_V1"]["reply"]["events"],
          "The five original observations from V1 were not preserved.")
    check((audit["V1"]["before_count"], audit["V1"]["after_count"]) == (5, 4)
          and len(audit["V1"]["edits"]) == 1, "The two blue block events in V1 were not merged.")
    for i, case in enumerate(CASES, 1):
        check(result["events"][f"fixture{i}"] == event_rows(*case),
              f"The reviewed events for V{i} differ from the video script.")
    export_bundle(result, folder, sources, clips=True)
    summary = verify(folder)
    summary["model_calls"] = 0
    summary["max_depth"] = result["max_depth"]
    summary["split_modes"] = splits
    summary["global_review"] = {k: report[k] for k in ("before","after","dynamics_count","stop")}
    summary["event_counts"] = {v: [row["before_count"], row["after_count"]]
                               for v, row in audit.items()}
    summary["scripted_replies"] = dict(sorted(Counter(r["role"] for r in mock.trace.values()).items()))
    summary["inputs_sha256"] = {p.name:sha256(p.read_bytes()).hexdigest() for p in sources.values()}
    summary["prompts_sha256"] = {p.name:sha256(p.read_bytes()).hexdigest()
                                 for p in sorted((ROOT/"prompts").glob("*.md"))}
    for name, data in (("trace", dict(sorted(mock.trace.items()))), ("checks", summary)):
        (out/(name+".json")).write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf-8")
    print(f"PASS | 4 videos | {len(mock.trace)} scripted replies | 0 API calls | V1: 5 -> 4 events | 20 clips | 40 boundary frames")
    print(folder/"flow.html")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="New folder only. Defaults to outputs/repro-<random>.")
    args = parser.parse_args()
    asyncio.run(main((args.out or OUTPUT/("repro-"+uuid4().hex[:8])).resolve()))
