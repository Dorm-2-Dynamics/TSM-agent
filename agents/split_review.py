"""Reopen under-segmented observations before removing or sharing any nodes."""
from bisect import bisect_right

from agents import count_label
from agents.event_review import _select
from agents.merge_tree import Index
from agents.mode_review import _context, _translate
from agents.observer import spread
from agents.sampling import sample
from agents.sequence import event_id, ordinal
from core.config import CFG
from core.qwen_client import image_budget, InvalidReply, RequestLimit, VisualLimitError, requests_left, reserve_requests
from core.tree import require, word

INVALID = (ValueError, KeyError, IndexError, TypeError, AttributeError)
REBUILD_CALLS = 3  # stage, mode, verifier


def _mode(state, v, t):
    return next(mid for mid in state.leaves[v] if state.parts[mid][v]['start'] <= t < state.parts[mid][v]['end'])


def _gallery(state, pool, cap):
    gallery, refs = [], {}
    n = cap // len(state.leaves)
    require(n >= 1, 'The frame budget cannot cover every trajectory')
    for v in state.leaves:
        obs, frames = pool[v]
        ends = [e['end'] for e in obs['events']]
        # Retain a representative of each event where possible, then fill
        # with its interior. Use real PTS only in the private lookup table.
        chosen = _select([(t,p) for t,p in frames if 0 <= t < ends[-1]], obs['events'], n)
        require(chosen, f'No frames available for {v}')
        for t, path in chosen:
            key = f'F{len(gallery)+1}'
            eid, mid = event_id(1+bisect_right(ends, t)), _mode(state, v, t)
            refs[key] = dict(video=v, event=eid, mode=mid, time=t, frame=key)
            gallery.append((f'{key} {v} {eid} {mid}', path))
    return gallery, refs


def _proposals(reply, refs, events):
    word(reply['summary'])
    proposals, seen = [], set()
    require(isinstance(reply['proposals'], list), 'Missing proposal list')
    for p in reply['proposals']:
        v, key, anchors = word(p['video']), word(p['event']), p['anchors']
        require((v,key) not in seen, 'List each event only once')
        seen.add((v,key))
        require(isinstance(anchors, list) and anchors and all(
            f in refs and (refs[f]['video'],refs[f]['event']) == (v,key) for f in anchors),
            'A proposal must cite frames from this event and video')
        points = [refs[f]['time'] for f in anchors]
        require(points == sorted(set(points)), 'Proposed frame times must increase strictly')
        e = events[v][ordinal(key)-1]
        proposals.append(dict(video=v, event=key, start=e['start'], end=e['end'],
                              original_event=e, anchors=points, reason=word(p['reason']), applied=False, decision='',
                              verdict='', cuts=[], evidence=[]))
    return proposals


async def _propose(model, state, pool, context, events, think, row):
    cap = image_budget(model, CFG['split_review_max_frames'])
    while True:
        gallery, refs = _gallery(state, pool, cap)
        try:
            reply = await model.ask('split_review', context, gallery, think=think,
                                    validate=lambda r: _proposals(r, refs, events))
            row.update(frames=len(gallery), summary=reply['summary'], proposals=_proposals(reply, refs, events))
            return
        except VisualLimitError:
            if len(gallery) <= len(state.leaves):
                raise
            cap = max(len(state.leaves), len(gallery)//2)


async def _focus(p, frames, path, folder, q, cap):
    """Read bounded neighbourhoods from the source, including for singleton paths."""
    a, b = p['start'], p['end']
    points = {t: f for t, f in frames if a <= t < b}
    local = {}
    # Do not let an unbounded proposal consume the entire request or decoder.
    require(2*(len(p['anchors'])+1) <= cap, 'The frame budget cannot verify all proposed boundaries')
    radius = max(1/q['fps'], 6/q['review_fps'])
    for t in p['anchors']:
        left, right = max(a, t-radius), min(b, t+radius)
        dense = await sample(path, folder, left, right, q['review_fps'], q['width'])
        local.update((s,f) for s,f in dense if left <= s < right)
    require(local, 'Could not sample the selected interval in the original video')
    points.update(local)
    return points, local


def _batch_input(batch, state, cap):
    items, gallery, refs = {}, [], {}
    for i, (p, points, local) in enumerate(batch, 1):
        key = f'P{i}'
        v, eid = p['video'], p['event']
        n = cap // len(batch)
        # Include context on both sides without decimating the dense region
        # back to the original frame rate.
        outside = sorted(points.keys() - local.keys())
        chosen = set(spread(outside, min(n//3, max(2, n-len(local)))))
        chosen.update(spread(sorted(local), n-len(chosen)))
        chosen.update(spread(sorted(points.keys()-chosen), n-len(chosen)))
        require(len(chosen) >= 4, 'Distinct frames are required on both sides of the boundary')
        item = items[key] = dict(video=v, event=eid, frames=[], local=[], max_cuts=len(p['anchors']))
        for t in sorted(chosen):
            f = f'F{len(gallery)+1}'
            refs[f] = dict(video=v, event=eid, time=t, frame=f, mode=_mode(state, v, t))
            item['frames'].append(f)
            if t in local:
                item['local'].append(f)
            gallery.append((f'{f} {v} {eid} {key}', points[t]))
    return items, gallery, refs


def _check(item, answer, refs, p, original):
    decision, reason = answer['decision'], word(answer['reason'])
    cuts, parts = answer['cuts'], answer['parts']
    require(decision in ('keep','split','uncertain'), 'Unknown review decision')
    if decision != 'split':
        require(cuts == parts == [], 'Keep cuts and parts empty when retaining the original event')
        return dict(decision=decision, verdict=reason)
    require(isinstance(cuts, list) and 0 < len(cuts) <= len(p['anchors']) and
            all(f in item['local'] for f in cuts), 'Cuts must reference local frames for this item and cannot exceed the number of proposed boundaries')
    times = [refs[f]['time'] for f in cuts]
    require(times == sorted(set(times)) and p['start'] < times[0] and times[-1] < p['end'],
            'Cut times must increase strictly within the original event')
    require(isinstance(parts,list) and len(parts) == len(cuts)+1, 'The number of segments must be one greater than the number of cuts')
    replacements, evidence = [], []
    before = original['before']
    for part, a, b in zip(parts, [p['start'], *times], [*times, p['end']]):
        available = [f for f in item['frames'] if a <= refs[f]['time'] < b]
        cited = part['evidence']
        require(len(available) >= 2 and isinstance(cited, list) and cited and
                all(f in available for f in cited), 'Each segment needs at least two frames and citations to evidence from that segment')
        evidence.extend(refs[f] for f in dict.fromkeys(cited))
        after = word(part['after'])
        if b == p['end']:
            after = original['after']
        replacements.append(dict(start=a, end=b, before=before, after=after,
                                 action=word(part['action']), uncertain=original.get('uncertain',False)))
        before = after
    return dict(decision=decision, verdict=reason, evidence=evidence, cuts=times, replacements=replacements)


async def _judge(model, batch, state, context, events, think, row):
    cap = image_budget(model, CFG['split_review_max_frames'])
    while True:
        items, gallery, refs = _batch_input(batch, state, cap)

        def parse(reply, partial=False):
            checks = reply['checks']
            require(isinstance(checks,dict) and checks.keys() <= items.keys(), 'Unknown review item ID')
            results = []
            for k, (p, _, _) in zip(items, batch):
                original = events[p['video']][ordinal(p['event'])-1]
                try:
                    results.append(_check(items[k], checks[k], refs, p, original))
                except INVALID as exc:
                    if not partial:
                        raise ValueError(f'Invalid evidence or cuts for {k}. {exc}') from None
                    results.append(dict(decision='uncertain', verdict=f'Invalid review format. Kept the original event. {exc}'))
            return results

        try:
            reply = await model.ask('split_check', dict(context, items=items), gallery, think=think, validate=parse)
            decisions = parse(reply)
        except InvalidReply as exc:
            if not exc.reply:
                raise
            decisions = parse(exc.reply, partial=True)
        except VisualLimitError:
            if len(gallery) <= 4*len(batch):
                raise
            cap = max(4*len(batch), len(gallery)//2)
            continue
        row['check_frames'] += len(gallery)
        for (p, _, _), decision in zip(batch, decisions):
            p.update(decision)
        return


async def _confirm(model, state, context, events, pool, paths, folder, q, think, row, pending):
    cap = image_budget(model, CFG['split_review_max_frames'])
    batch, points = [], {}
    used = 0
    async def judge():
        try:
            await _judge(model, batch, state, context, events, think, row)
        except (*INVALID, OSError) as exc:
            detail = str(exc)[:150] if isinstance(exc,(ValueError,ConnectionError)) else type(exc).__name__
            for p, _, _ in batch:
                p.update(decision='uncertain', verdict=f'Independent review of this batch was incomplete. Kept the original event. {detail}')

    for p in pending:
        if not requests_left(model):
            p.update(decision='uncertain', verdict='Insufficient requests. Kept the original event')
            continue
        v = p['video']
        try:
            frames, local = await _focus(p, pool[v][1], paths[v], folder, q, cap)
            require(len(frames) >= 4, 'Insufficient frames on both sides of the boundary')
        except (OSError, ValueError) as exc:
            p.update(decision='uncertain', verdict=f'Could not review additional frames. Kept the original event. {exc if isinstance(exc,ValueError) else "Could not read the original video"}')
            continue
        points[v,p['event']] = frames
        allocation = min(cap, max(18, len(local)+6))
        if batch and used+allocation > cap:
            await judge()
            batch = []
            used = 0
        batch.append((p, frames, local))
        used += allocation
        if used >= cap:
            await judge()
            batch = []
            used = 0
    if batch:
        await judge()
    return points


def _updated(pool, edits, points, confirmed):
    fresh, required = {}, {}
    for v, (obs, frames) in pool.items():
        stamps = dict(frames)
        events = []
        for i,e in enumerate(obs['events'],1):
            key = (v, event_id(i))
            if key in edits:
                p = edits[key]
                events.extend(p['replacements'])
                confirmed[v].update(p['cuts'])
                stamps.update(points[key])
            else:
                events.append(e)
        if confirmed[v]:
            required[v] = [event_id(i) for i,e in enumerate(events,1) if e['end'] in confirmed[v]]
        fresh[v] = dict(obs, events=events), sorted(stamps.items())
    return fresh, required


async def review_splits(model, result, pool, paths, folder, q, log, rebuild):
    """Commit only after an isolated task rebuild preserves every accepted cut."""
    before = sum(len(obs['events']) for obs, _ in pool.values())
    audit = result['split_review'] = dict(before=before, after=before, rounds=[], warnings=[], stop='')
    reverse = {real:v for v,real in result['aliases'].items()}
    think = result['quality'] != 'fast'
    stops = []
    async def review_task(index, task):
        task_id = task['id']
        subset = {reverse[real]:pool[reverse[real]] for real in task['video_ids']}
        durations = {v:obs['duration'] for v,(obs,_) in subset.items()}
        confirmed = {v:set() for v in subset}
        rejected = set()
        stop = 'Reached the split review round limit'
        for i in range(1, CFG['split_review_rounds']+1):
            events = {v:obs['events'] for v,(obs,_) in subset.items()}
            count = sum(map(len,events.values()))
            row = dict(task_id=task_id, round=i, before=count, after=count, proposals=[],
                       summary='', frames=0, check_frames=0)
            audit['rounds'].append(row)
            log(85, f'{task_id} · Split review · Round {i} · Checking for missed progress boundaries within events')
            try:
                if requests_left(model) < 1:
                    raise RequestLimit('Insufficient requests')
                state = Index(_translate(task,reverse), durations)
                context = _context(state, events)
                proposal_context = dict(context)
                if len(result['tasks']) == 1 and result['warnings']:
                    proposal_context['feedback'] = result['warnings'][-8:]
                with reserve_requests(min(REBUILD_CALLS+1,requests_left(model)-1)):
                    await _propose(model, state, subset, proposal_context, events, think, row)
                if not row['proposals']:
                    stop = 'No new boundaries were proposed within events'
                    break
                def signature(p):
                    return p['video'],p['start'],p['end'],tuple(p['anchors'])
                pending = []
                for p in row['proposals']:
                    if signature(p) in rejected:
                        p.update(decision='keep', verdict='This interval and proposal have already been reviewed. Kept the original decision')
                    else:
                        pending.append(p)
                if not pending:
                    stop = 'All candidates have been reviewed and the evidence is unchanged'
                    break
                if requests_left(model) < REBUILD_CALLS + 1:
                    raise RequestLimit('Insufficient requests for an independent review and a rebuild of this task')
                log(85, f"{task_id} · Split review · Sampling additional frames for independent review of "
                        f"{count_label(len(pending), 'event')}")
                with reserve_requests(REBUILD_CALLS):
                    points = await _confirm(model, state, context, events, subset, paths, folder, q,
                                            think, row, pending)
                edits = {(p['video'],p['event']):p for p in pending if p['decision']=='split'}
                uncertain = [p for p in pending if p['decision']=='uncertain']
                if uncertain:
                    audit['warnings'].append(f"{task_id} · Split review could not confirm changes to "
                                             f"{count_label(len(uncertain), 'event')}. Kept the original segmentation.")
                rejected.update(signature(p) for p in pending if p['decision']!='split')
                if not edits:
                    stop = 'No new boundaries passed independent review and frame validation'
                    break
                fresh, required = _updated(subset, edits, points, confirmed)
                log(85, f'{task_id} · Split review · Rebuilding stages and modes from verified progress boundaries')
                changes = await rebuild(index, fresh, required)
                updated = changes['tasks'][index]
                checked = Index(_translate(updated,reverse), durations)
                require(checked.leaves.keys() == subset.keys(), 'Rebuilding changed the task membership')
                for v, cuts in confirmed.items():
                    require(cuts <= {checked.parts[mid][v]['end'] for mid in checked.leaves[v]},
                            f'A verified boundary for {v} was lost during the rebuild')
                row.update(original=state.task, after=sum(len(obs['events']) for obs,_ in fresh.values()))
                row['original_reviews'] = [dict(r,video=reverse[r['video']]) for r in result['reviews']
                                           if r['video'] in task['video_ids']]
                if len(result['tasks']) == 1:
                    row['original_warnings'] = result['warnings']
                for r in row['original_reviews']:
                    if r['changed']:
                        v = r['video']
                        def boundaries(tree):
                            return {tree.parts[mid][v]['end'] for mid in tree.leaves[v]}
                        if boundaries(state) - boundaries(checked):
                            audit['warnings'].append(f'Some previously reviewed boundaries for {v} changed during the rebuild. Check the new boundaries.')
                for p in edits.values():
                    p['applied'] = True
                result.update(changes)
                pool.update(fresh)
                subset, task = fresh, updated
                audit['after'] += row['after'] - count
            except (*INVALID, OSError) as exc:
                detail = str(exc)[:180] if isinstance(exc,(ValueError,ConnectionError)) else type(exc).__name__
                stop = f'Split review was incomplete. Kept the last valid segmentation. {detail}'
                audit['warnings'].append(f'{task_id} · {stop}')
                for p in row['proposals']:
                    if not p['applied']:
                        p['verdict'] = (p['verdict']+' '+stop).strip()
                break
        if audit['rounds']:
            audit['rounds'][-1]['stop'] = stop
        stops.append(f'{task_id} · {stop}')
        log(85, f'{task_id} · Split review · {stop}')
    for index, task in enumerate(result['tasks']):
        remaining = len(result['tasks']) - index - 1
        spare = requests_left(model)
        first = REBUILD_CALLS+2
        protect = min(first*remaining, max(min(remaining,spare-1), spare-first))
        with reserve_requests(max(0,protect)):
            await review_task(index, task)
    audit['stop'] = '. '.join(stops)
    result['warnings'].extend(audit['warnings'])
