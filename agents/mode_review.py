"""Review removable time boundaries on individual trajectories, independently of mode identity."""
from bisect import bisect_right
from copy import deepcopy

from agents import count_label
from agents.hierarchy import ordered
from agents.merge_tree import Index
from agents.observer import spread
from agents.sampling import sample
from core.config import CFG
from core.qwen_client import image_budget, RequestLimit, VisualLimitError, requests_left, reserve_requests
from core.tree import require, walk, word


def _context(state, events):
    modes = {}
    for mid, m in state.modes.items():
        stage = state.stage[mid]
        spans = {}
        for v, p in state.parts[mid].items():
            a, b = p['start'], p['end']
            inside = {f'E{i}': e for i, e in enumerate(events[v], 1)
                      if a < e['end'] and b > e['start']}
            spans[v] = dict(events=list(inside), uncertain=p.get('uncertain', False),
                            partial=[k for k, e in inside.items() if e['start'] < a or e['end'] > b])
            if ' · Review finding - ' in p.get('reason', ''):
                spans[v]['finding'] = p['reason'].split(' · Review finding - ')[-1]
        modes[mid] = dict(stage=stage['id'], goal=stage['goal'], name=m['name'],
                          description=m['description'], ancestors=state.chains[mid][:-1], spans=spans)
    return dict(task=state.task['description'], observations=ordered(events), modes=modes, paths=state.leaves)


def _event(events, t):
    return f'E{1+bisect_right([e["end"] for e in events], t)}'


def _overview(state, events, frames, limit):
    # Equal allowance per trajectory, then per leaf, regardless of dwell time.
    gallery = []
    cap = limit // len(state.leaves)
    for v, path in state.leaves.items():
        groups = []
        for mid in path:
            seg = state.parts[mid][v]
            local = [(t, mid, p) for t, p in frames[v] if seg['start'] <= t < seg['end']]
            if local:
                groups.append(local)
        require(cap and groups, 'Insufficient frames to cover every trajectory')
        chosen = []
        for group in spread(groups, cap):
            n = max(1, min(5, cap // len(groups)))
            chosen.extend([group[len(group)//2]] if n == 1 else spread(group, n))
        for t, mid, path in chosen:
            gallery.append((f'{v} {_event(events[v], t)} {mid}', path))
    return gallery


def _proposals(reply, state, eligible):
    word(reply['summary'])
    items = reply['proposals']
    require(isinstance(items, list) and len(items) <= len(eligible), 'Invalid proposal count or type')
    proposals, seen = [], set()
    for row in items:
        edit = {k: word(row[k]) for k in ('source', 'target', 'kind', 'name', 'description', 'reason')}
        a, b = edit['source'], edit['target']
        require(edit['kind'] in ('serial', 'absorb'), 'Only adjacent time intervals in the same video may be proposed for merging')
        state.validate(edit)
        require((a, b) in eligible or (b, a) in eligible, 'Choose only adjacent intervals listed for this round')
        key = frozenset((a, b))
        require(key not in seen, 'Each mode pair may be proposed only once')
        seen.add(key)
        if edit['kind'] == 'absorb':
            edit.update(name=state.modes[b]['name'], description=state.modes[b]['description'])
        proposals.append(dict(edit, applied=False, source_name=state.modes[a]['name'],
                              target_name=state.modes[b]['name'], videos=state.pair(a, b)['videos']))
    return proposals


async def _propose(model, state, eligible, context, events, frames, think):
    pairs = [dict(modes=[a, b], **state.pairs[a, b]) for a, b in eligible]
    limit = image_budget(model, CFG['mode_review_max_frames'])
    while True:
        gallery = _overview(state, events, frames, limit)
        try:
            with reserve_requests(1):
                reply = await model.ask('mode_review', dict(context, pairs=pairs), gallery, think=think,
                                        validate=lambda x: _proposals(x, state, eligible))
            return reply['summary'], _proposals(reply, state, eligible), len(gallery)
        except VisualLimitError:
            if len(gallery) <= len(state.leaves):
                raise
            limit = max(len(state.leaves), len(gallery)//2)


async def _focus(state, edit, frames, paths, folder, q):
    """At least two distinct actual PTS per affected occurrence, or no merge."""
    selected = {}
    for mid, v in state.affected(edit):
        part = state.parts[mid][v]
        a, b = part['start'], part['end']
        points = {t: p for t, p in frames[v] if a <= t < b}
        if len(points) < 3 and paths.get(v):
            try:
                extra = await sample(paths[v], folder, a, b, min(q['review_fps'], 12/(b-a)), q['width'])
                points.update((t, p) for t, p in extra if a <= t < b)
            except (ValueError, OSError):
                pass
        if len(points) < 2:
            return {}
        selected[mid, v] = spread(sorted(points.items()), 5)
    return selected


def _judge_input(state, batch, events, cap):
    """Withhold the proposed type, explanation, survivor, and suggested labels."""
    pairs, gallery, refs = {}, [], {}
    n = min(5, cap // sum(len(group) for _, group in batch))
    require(n >= 2, 'The frame budget cannot cover every candidate segment')
    for i, (edit, group) in enumerate(batch, 1):
        key = f'P{i}'
        a, b = edit['source'], edit['target']
        pair = state.pair(a, b)
        ids = [a, b] if (a, b) in state.pairs else [b, a]
        pairs[key] = dict(modes=ids, **pair)
        # Order by actual route, not by the proposed direction of absorption.
        for mid, v in sorted(group, key=lambda k: (k[1], state.parts[k[0]][k[1]]['start'])):
            for t, path in spread(group[mid, v], n):
                ref = f'F{len(gallery)+1}'
                event = _event(events[v], t)
                refs[ref] = dict(pair=key, mode=mid, video=v, time=t, event=event)
                gallery.append((f'{ref} {v} {mid} {event} {key}', path))
    return pairs, gallery, refs


def _checks(reply, pairs, refs):
    checks = reply['checks']
    require(isinstance(checks, dict) and checks.keys() == pairs.keys(), 'An independent decision is required for each pair')
    for key, item in checks.items():
        decision, weak, cited = item['decision'], item['weak'], item['evidence']
        word(item['reason'])
        require(decision in ('keep', 'uncertain', 'serial', 'absorb'), 'Invalid boundary review decision')
        require(weak in pairs[key]['modes'] if decision == 'absorb' else weak == '', 'Invalid dependent mode ID')
        require(isinstance(cited, list) and all(f in refs and refs[f]['pair'] == key for f in cited),
                'A cited frame is missing or belongs to a different comparison')
        if decision not in ('keep', 'uncertain'):
            def occurrence(r):
                return r['mode'], r['video']
            require({occurrence(refs[f]) for f in cited} ==
                    {occurrence(r) for r in refs.values() if r['pair'] == key},
                    'Cite frames from each video in every mode under comparison')
    return checks


def _resolve(state, edit, item):
    """Agree on removal first. Relabel a survivor only on two serial judgments."""
    decision, weak = item['decision'], item['weak']
    edit.update(decision=decision, weak=weak, agreed=False)
    if decision in ('keep', 'uncertain'):
        verdict = 'The independent review did not support removing the boundary. Kept the original segments. '
    elif weak and weak != edit['source']:
        verdict = 'The dependent segment identified by the reviewer conflicts with the proposed merge direction. Kept the original segments. '
    else:
        kind = edit['kind']
        verdict = 'The independent review confirmed the proposal. '
        if kind != decision:
            # One reviewer saw continuity, the other saw a dependent part.
            # Neither justified discarding or renaming the substantive target.
            kind = 'absorb'
            target = state.modes[edit['target']]
            edit.update(name=target['name'], description=target['description'])
            verdict = 'Both reviewers support removing this boundary but disagree on whether to merge in sequence or absorb a dependent segment. Kept the main segment name and description. '
        edit.update(agreed=True, effective_kind=kind)
    edit['verdict'] = verdict + item['reason']


async def _judge(model, state, context, batch, events, think, row):
    cap = image_budget(model, CFG['mode_review_max_frames'])
    while True:
        pairs, gallery, refs = _judge_input(state, batch, events, cap)
        try:
            answer = await model.ask('mode_check', dict(context, pairs=pairs), gallery, think=think,
                                     validate=lambda x: _checks(x, pairs, refs))
            checks = _checks(answer, pairs, refs)
            break
        except VisualLimitError:
            minimum = 2*sum(len(group) for _, group in batch)
            if len(gallery) <= minimum:
                raise
            cap = max(minimum, len(gallery)//2)
    row['frames'] += len(gallery)
    for key, (edit, _) in zip(pairs, batch):
        item = checks[key]
        _resolve(state, edit, item)
        edit['evidence'] = [dict(refs[f], frame=f) for f in item['evidence']]


async def _confirm(model, state, context, events, frames, paths, folder, q, think, row):
    batch, used = [], 0
    for edit in row['proposals']:
        group = await _focus(state, edit, frames, paths, folder, q)
        if not group or 2*len(group) > image_budget(model, CFG['mode_review_max_frames']):
            edit['verdict'] = 'Insufficient frames to verify each segment. Kept the original segments.'
            continue
        if 2*(used+len(group)) > image_budget(model, CFG['mode_review_max_frames']):
            await _judge(model, state, context, batch, events, think, row)
            batch, used = [], 0
        batch.append((edit, group))
        used += len(group)
    if batch:
        await _judge(model, state, context, batch, events, think, row)
    # Compare against the same pre-round snapshot. Any overlapping chain
    # must face a new review with the actual merged spans in a later round.
    accepted, updated = [], state
    for edit in row['proposals']:
        if edit.get('agreed'):
            try:
                # Keep the proposer's original kind in the audit.
                updated = state.apply([dict(e, kind=e['effective_kind']) for e in accepted + [edit]])
            except ValueError as exc:
                edit['verdict'] += f' Local validation rejected the merge. {exc}.'
            else:
                accepted.append(edit)
                edit['applied'] = True
    for edit in accepted:
        target = edit['target']
        # A merge may leave a single child for just one member. Report the
        # actual surviving node on each affected path, including a folded parent.
        edit['survivors'] = list(dict.fromkeys(
            next(mid for mid in reversed(state.chains[target]) if v in updated.parts.get(mid, {}))
            for v in edit['videos']))
    return updated


def _signature(state, a, b):
    # A shared mode can shrink on another video without changing this boundary.
    return frozenset((mid, v, state.parts[mid][v]['start'], state.parts[mid][v]['end'])
                     for mid in (a, b) for v in state.pair(a, b)['videos'])


async def _review_task(model, state, audit, events, frames, paths, folder, q, think, log, protected=()):
    rejected = set()
    for i in range(1, CFG['mode_review_rounds']+1):
        adjacent = [pair for pair, info in state.pairs.items() if info['relation'] == 'adjacent']
        available = [(a,b) for a,b in adjacent if not any(
            (v,state.parts[a][v]['end']) in protected for v in state.pairs[a,b]['videos'])]
        if adjacent and not available:
            audit['stop'] = 'All remaining boundaries mark independently verified changes in progress'
            break
        eligible = [pair for pair in available if _signature(state, *pair) not in rejected]
        if not eligible:
            audit['stop'] = 'The remaining candidates were rejected and the evidence is unchanged' if adjacent else 'No adjacent segments'
            break
        log(86, f"{audit['task_id']} · Boundary review · Round {i} · Comparing progress and dynamics in adjacent segments")
        row = dict(round=i, proposals=[], summary='', frames=0)
        try:
            if requests_left(model) < 2:
                raise RequestLimit('Insufficient requests for a proposal and an independent review')
            context = _context(state, events)
            row['summary'], row['proposals'], row['frames'] = await _propose(
                model, state, eligible, context, events, frames, think)
            audit['rounds'].append(row)
            if not row['proposals']:
                audit['stop'] = 'No new merge proposals'
                break
            log(86, f"{audit['task_id']} · Boundary review · Independently checking frames and state changes for "
                    f"{count_label(len(row['proposals']), 'mode pair')}")
            updated = await _confirm(model, state, context, events, frames, paths, folder, q, think, row)
        except (ValueError, KeyError, IndexError, TypeError, AttributeError, ConnectionError, OSError) as exc:
            audit['stop'] = 'Boundary review was incomplete in this round. Kept the previous structure. ' + (str(exc)[:180] if isinstance(
                exc, (ValueError, ConnectionError)) else type(exc).__name__)
            audit['incomplete'] = True
            break
        if updated is state:
            audit['stop'] = 'No merge passed all checks'
            break
        for edit in row['proposals']:
            if not edit.get('agreed'):
                rejected.add(_signature(state, edit['source'], edit['target']))
        state = updated
    else:
        audit['stop'] = ('Reached the boundary review round limit' if any(len(route) > 1 for route in state.leaves.values())
                         else 'No remaining candidates')
    return state


def _translate(task, mapping):
    task = deepcopy(task)
    task['video_ids'] = [mapping[v] for v in task['video_ids']]
    for _, _, seg in walk(task['stages']):
        seg['video_id'] = mapping[seg['video_id']]
    return task


def _records(initial, state, records):
    """Keep the live recursion index navigable. Original decisions stay in the audit."""
    for old in records:
        mid = old['mode_id']
        if mid not in state.modes:
            continue
        path = state.chains[mid]
        members = list(state.parts[mid])
        split = bool(state.modes[mid]['stages'])
        decision = 'split' if split else 'stop'
        retained = {v: old['retained'].get(v, 'Kept the parent segment after merging') for v in members
                    if split and mid in state.leaves[v]}
        changed = (initial.parts[mid] != state.parts[mid] or old['path'] != path or
                   old['decision'] != decision or (split and old['retained'] != retained))
        if not changed:
            yield old
        else:
            yield dict(mode_id=mid, depth=len(path), path=path, members=members, retained=retained,
                       decision=decision, source='mode_review',
                       reason='Kept separate substage paths after boundary review' if split else 'Kept a single mode after boundary review')


def confirmed_boundaries(result):
    return {(p['video'], t) for row in result.get('split_review',{}).get('rounds',[])
            for p in row['proposals'] if p['applied'] for t in p['cuts']}


async def review_modes(model, result, captures, paths, folder, q, log):
    aliases = result['aliases']
    reverse = {v: k for k, v in aliases.items()}
    durations = {v: obs['duration'] for v, (obs, _) in captures.items()}
    reports = []
    new_records = []
    records = result['recursion']
    protected = confirmed_boundaries(result)
    for i, task in enumerate(result['tasks']):
        initial = Index(_translate(task, reverse), durations)
        events = {v: captures[v][0]['events'] for v in initial.leaves}
        frames = {v: captures[v][1] for v in initial.leaves}
        audit = dict(task_id=task['id'], before=len(initial.modes), rounds=[])
        reports.append(audit)
        remaining = len(result['tasks']) - i - 1
        with reserve_requests(2*min(remaining, max(0, requests_left(model)//2 - 1))):
            state = await _review_task(model, initial, audit, events, frames, paths, folder, q,
                                       result['quality'] != 'fast', log, protected)
        audit['after'] = len(state.modes)
        if audit.get('incomplete'):
            result['warnings'].append(f"{task['id']} · {audit['stop']}")
        if state is not initial:
            audit['original'] = initial.task
            audit['original_recursion'] = [r for r in records if r['mode_id'] in initial.modes]
            # A subsequent text-only edit must never point at a removed node or
            # misrepresent a pre-merge correction as the current label.
            before = initial.modes.keys() | {s['id'] for s in initial.stage.values()}
            labels = {mid: (m['name'], m['description']) for mid, m in state.modes.items()}
            labels.update({s['id']: (s['name'], s['goal']) for s in state.stage.values()})
            fixes = result['label_fixes']
            if any(f['id'] in before for f in fixes):
                audit['original_label_fixes'] = [f for f in fixes if f['id'] in before]
                result['label_fixes'] = [f for f in fixes if f['id'] not in before or
                                         labels.get(f['id']) == (f['name'], f['description'])]
            result['tasks'][i] = _translate(state.task, aliases)
        new_records.extend(_records(initial, state, records))
        log(87, f"{task['id']} · Boundary review · Modes {audit['before']} → {audit['after']} · {audit['stop']}")
    result.update(mode_review=dict(tasks=reports), recursion=new_records)
