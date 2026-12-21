"""Compare every trajectory once, before assigning the event IDs used by stage."""
from bisect import bisect_right
from math import isfinite

from agents import count_label
from agents.sequence import event_id, ordinal
from agents.observer import spread
from core.config import CFG
from core.qwen_client import image_budget, MAX_BASE64_IMAGES, InvalidReply, VisualLimitError
from core.tree import require, word


def _select(frames, events, limit):
    """Prefer a representative of each event, then fill gaps across the video."""
    if len(frames) <= limit:
        return frames
    ends = [e['end'] for e in events]
    by_event = {}
    for i, (t, _) in enumerate(frames):
        by_event.setdefault(bisect_right(ends, t), []).append(i)
    middle = [indices[len(indices)//2] for indices in by_event.values()]
    chosen = set(spread(middle, limit))
    if len(chosen) < limit:
        remaining = [i for i in range(len(frames)) if i not in chosen]
        chosen.update(spread(remaining, limit-len(chosen)))
    return [frames[i] for i in sorted(chosen)]


def review_inputs(captures, *, limit=MAX_BASE64_IMAGES):
    """Use only within-job aliases and allowlisted fields. Never truncate event text."""
    budget = CFG['event_review_max_frames']
    require(type(budget) is int and budget >= len(captures),
            'event_review_max_frames must be an integer allowing at least one frame per trajectory')
    # Also protect existing installations whose YAML still requests 320.
    budget = min(budget, limit, MAX_BASE64_IMAGES)
    quota = {}
    # Give short videos their full sequence and redistribute the remaining slots.
    for v in sorted(captures, key=lambda key: len(captures[key][1])):
        n = min(len(captures[v][1]), budget // (len(captures)-len(quota)))
        require(n > 0, f'{v} has no frames available for event review')
        quota[v] = n
        budget -= n
    trajectories, images, times = {}, [], {}
    for v, (obs, frames) in captures.items():
        events = obs['events']
        fields = ('start', 'end', 'action', 'before', 'after', 'uncertain')
        trajectories[v] = dict(duration=obs['duration'], events={
            event_id(i): {k: e[k] for k in fields} for i, e in enumerate(events, 1)
        })
        ends = [e['end'] for e in events]
        times[v] = []
        for t, path in _select(frames, events, quota[v]):
            key = event_id(bisect_right(ends, t)+1)
            images.append((f'{v} {key} {t:.3f}s', path))
            times[v].append(t)
    return dict(trajectories=trajectories), images, times


def _replacement(v, source, rows, stamps):
    require(isinstance(rows, list) and rows, f'{v} requires a nonempty list of replacement events')
    start, stop = source[0]['start'], source[-1]['end']
    old_cuts = {e['end'] for e in source}
    # A printed timestamp such as 2.508s may denote an actual PTS of 2.508333...
    visible = {float(f'{t:.3f}'): t for t in stamps if start <= t < stop}
    result = []
    for i, row in enumerate(rows):
        end = row['end']
        require(type(end) in (int, float) and start < end <= stop and isfinite(end),
                f'End times in seconds for {v} must increase strictly within the original interval')
        if i == len(rows)-1:
            require(end == stop, f'The final event in {v} must end at {stop} seconds')
        elif end not in old_cuts:
            require(end in visible, f'In {v}, the new boundary at {end} must match a sampled frame from that trajectory')
            end = visible[end]
        require(start < end <= stop, f'A sampled timestamp in {v} is out of bounds or repeated')
        require('start' not in row or row['start'] == start, f'Use the supplied start time for {v}')
        require(type(row['uncertain']) is bool, f'The uncertain field for {v} must be a boolean')
        result.append(dict(start=start, end=float(end), action=word(row['action']),
                           before=word(row['before']), after=word(row['after']),
                           uncertain=row['uncertain']))
        start = end
    for e in result:
        if e['start'] not in old_cuts | {source[0]['start']} or e['end'] not in old_cuts:
            require(any(e['start'] <= t < e['end'] for t in visible.values()),
                    f'Each new boundary in {v} requires sampled frames from this trajectory on both sides')
    return result


def _trajectory(v, original, proposal, stamps):
    """All genuine edits for one video must validate against the same input."""
    reason = word(proposal['reason'])
    require(isinstance(proposal['edits'], list), 'edits must be an array')
    pos, events, changes, skipped = 0, [], [], []
    for edit in proposal['edits']:
        a, b = ordinal(edit['first'])-1, ordinal(edit['last'])
        require(0 <= a < b <= len(original), 'The edit range is reversed or out of bounds')
        source = original[a:b]
        replacement = _replacement(v, source, edit['replacement'], stamps)
        # Compare the actual PTS, not rounded labels or number of pieces. A
        # no-op cannot overwrite text, uncertainty flags, or consume a range.
        if [e['end'] for e in source] == [e['end'] for e in replacement]:
            skipped.append(f"{edit['first']}–{edit['last']} has unchanged boundaries. Skipped this edit.")
            continue
        require(pos <= a, 'Edit ranges overlap or are out of order')
        events.extend(original[pos:a])
        events.extend(replacement)
        changes.append(dict(first=edit['first'], last=edit['last'],
                            reason=word(edit['reason']), replacement=replacement))
        pos = b
    events.extend(original[pos:])
    audit = dict(reason=reason, edits=changes)
    if skipped:
        audit['skipped'] = skipped
    return events, audit


def apply_review(answer, captures, times, *, recover=False):
    """Validate strictly for the SDK retry. Isolate bad rows only after it fails."""
    rows = answer.get('trajectories') if isinstance(answer,dict) else None
    if not recover:
        require(isinstance(rows, dict) and rows.keys() == captures.keys(),
                'trajectories must cover every input video with exactly the supplied IDs')
    # Missing videos can fall back independently. Unknown IDs may indicate
    # a shifted numbering scheme, so don't guess which trajectory is which.
    unmapped = not isinstance(rows, dict) or not rows or not rows.keys() <= captures.keys()
    updated, audit, warnings = {}, {}, []
    for v, (obs, frames) in captures.items():
        original, stamps = obs['events'], times[v]
        try:
            require(not unmapped, 'The response is malformed or contains unknown video IDs')
            require(v in rows, 'Missing review for this video')
            events, item = _trajectory(v, original, rows[v], stamps)
        except (ValueError, KeyError, TypeError) as exc:
            detail = str(exc)[:150] if isinstance(exc,ValueError) else 'A field is missing or has the wrong type'
            if not recover:
                raise ValueError(f'Event review for {v} failed validation. {detail}') from None
            events = original
            item = dict(reason='Event review failed validation. Kept the initial observations from this run.', edits=[],
                        skipped=[detail], fallback=True)
            warnings.append(f'Event review for {v} failed validation. Kept the original segments. {detail}')
        updated[v] = (dict(obs, events=events), frames)
        audit[v] = dict(before_count=len(original), after_count=len(events),
                        original=original, frame_times=stamps, **item)
    report = dict(trajectories=audit, frame_count=sum(map(len, times.values())))
    if warnings:
        report['warnings'] = (['The event review could not be matched to the input trajectories. Kept the initial segments for every video.']
                              if unmapped else warnings)
    return updated, report


async def review_events(model, captures, think, log=None):
    limit = image_budget(model)
    require(limit >= len(captures), 'Increase Max images per request to cover every video in the review.')
    retried = False
    while True:
        data, images, times = review_inputs(captures, limit=limit)
        if log:
            event_count = sum(len(row["events"]) for row in data["trajectories"].values())
            log(41, f'Event review · {count_label(len(captures), "trajectory", "trajectories")} · '
                    f'{count_label(event_count, "event")} · {count_label(len(images), "frame")}')

        def validate(answer):
            return apply_review(answer, captures, times)

        try:
            reply = await model.ask('event_review', data, images, think=think, validate=validate)
        except InvalidReply as exc:
            # Never reuse the first failed reply or combine attempts.
            updated, audit = apply_review(exc.reply, captures, times, recover=True)
            if log:
                count = sum(bool(row.get('fallback')) for row in audit['trajectories'].values())
                log(41, f'Event review failed validation for {count_label(count, "trajectory", "trajectories")}. '
                        'Kept the original segments')
            return updated, audit
        except VisualLimitError as exc:
            if len(images) <= len(captures) or (not exc.local and retried):
                raise
            # Rebuild labels AND admissible cut times from the smaller selection.
            # Never drop a trajectory, truncate its events or skip the review.
            retried = retried or not exc.local
            limit = max(len(captures), len(images)//2)
            if log:
                log(41, 'Event review exceeded the frame or request size limit. '
                        f'Retrying with all events and {count_label(limit, "frame")}')
            continue
        return validate(reply)
