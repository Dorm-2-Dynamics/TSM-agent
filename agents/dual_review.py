"""Independent visual judgements of local mechanism and task-relative progress."""
from dataclasses import dataclass

from agents.mode_review import _event
from agents.observer import spread
from agents.sampling import sample
from core.config import CFG
from core.qwen_client import image_budget, InvalidReply, RequestLimit, VisualLimitError, requests_left, reserve_requests
from core.tree import require, word


@dataclass
class Evidence:
    tree: object
    events: dict
    frames: dict
    paths: dict
    folder: object
    quality: dict

    async def samples(self, mid, video, dense):
        seg = self.tree.parts[mid][video]
        a, b = seg['start'], seg['end']
        points = {t:p for t,p in self.frames[video] if a <= t < b}
        if (dense or len(points) < 3) and self.paths.get(video):
            try:
                extra = await sample(self.paths[video], self.folder, a, b,
                                     min(self.quality['review_fps'], 24/(b-a)), self.quality['width'])
                points.update((t,p) for t,p in extra if a <= t < b)
            except (ValueError, OSError):
                pass
        return sorted(points.items())


def _spans(tree, pairs):
    return list(dict.fromkeys((mid, v) for pair in pairs for mid in pair for v in tree.parts[mid]))


def batches(tree, pairs, model=None):
    # Sharing a frame between pairs which contain exactly the same occurrence
    # saves tokens. Keep every occurrence of both modes, including repeat visits.
    batch = []
    for key in pairs:
        if batch and (len(batch) >= 16 or
                      2*len(_spans(tree, batch+[key])) > image_budget(model, CFG['global_review_max_frames'])):
            yield batch
            batch = []
        batch.append(key)
    if batch:
        yield batch


def _inputs(role, context, profiles, pairs, refs):
    ids = list(dict.fromkeys(mid for group in pairs.values() for mid in group))
    # Rebuild the index from the actual gallery for this request. In particular,
    # frame IDs can change after a size retry or when requesting denser evidence.
    frame_ids = {}
    for ref, item in refs.items():
        frame_ids.setdefault((item['mode'], item['video']), []).append(ref)
    if role == 'dynamics_reviewer':
        # No global position, inferred class, proposal or progress judgement.
        modes = {}
        for mid in ids:
            modes[mid] = {v: dict(uncertain=s['uncertain'], partial=s['partial'],
                                  frame_ids=frame_ids[mid,v],
                                  events={k:context['observations'][v][k] for k in s['events']})
                          for v,s in context['modes'][mid]['spans'].items()}
        return dict(pairs=pairs, modes=modes)
    # Do not condition the progress judge on the mechanism judgement or on
    # proposed shared identities. Include full event history and remaining goals.
    relevant = {m:{k:x for k,x in profiles[m].items() if k != 'dynamics'} for m in ids}
    modes = context['modes'].copy()
    for mid in ids:
        spans = {v:dict(s, frame_ids=frame_ids[mid,v]) for v,s in modes[mid]['spans'].items()}
        modes[mid] = dict(modes[mid], spans=spans)
    return dict(context, modes=modes, pairs=pairs, profiles=relevant)


def _judgement(row, mids, fields, refs):
    require(isinstance(row, dict), 'Missing decision object')
    votes = {k:row.get(k) for k in fields}
    for field, value in votes.items():
        require(value in ('same','different','uncertain'), f'Invalid decision in {field}')
    verdict = next(x for x in ('different','uncertain','same') if x in votes.values())
    citations = row.get('evidence')
    require(isinstance(citations,list) and all(isinstance(f,str) and f in refs and
            refs[f]['mode'] in mids for f in citations), 'evidence may refer only to frame_ids for this mode pair')
    if verdict == 'same':
        expected = {(r['mode'],r['video']) for r in refs.values() if r['mode'] in mids}
        cited = {(refs[f]['mode'],refs[f]['video']) for f in citations}
        missing = ', '.join(f'{mid}/{v}' for mid,v in sorted(expected-cited))
        require(not missing, f'A "same" decision requires frame citations for {missing}. Check the frame_ids for every member')
    return dict(votes=votes, verdict=verdict, reason=word(row.get('reason')),
                evidence=[refs[f] for f in dict.fromkeys(citations)])


def _parse(role, answer, pairs, refs, *, audit=None):
    checks = answer.get('checks')
    require(isinstance(checks, dict) and checks.keys() <= pairs.keys(), 'Review each pair without adding IDs')
    fields = ('decision',) if role == 'dynamics_reviewer' else ('entry','exit','context')
    results, issues = {}, []
    for key, mids in pairs.items():
        try:
            results[mids] = _judgement(checks.get(key), mids, fields, refs)
        except ValueError as exc:
            issue = f'{key} ({mids[0]}, {mids[1]}) - {exc}'
            issues.append(issue)
            results[mids] = dict(votes=dict.fromkeys(fields,'uncertain'), verdict='uncertain',
                                 reason='This review failed validation. Treat the result as uncertain. '+issue,
                                 evidence=[], invalid=True)
    # Validation remains strict on both attempts. Only an exhausted retry with
    # some independently valid rows can be recovered, never a failed batch.
    if issues:
        require(audit is not None and len(issues)<len(pairs), '. '.join(issues))
        axis = 'Dynamics' if role == 'dynamics_reviewer' else 'Progress'
        audit.setdefault('notes', []).extend(f'{axis} review failed validation. Treat the result as uncertain. {s}' for s in issues)
    return results


async def _ask(model, role, context, profiles, keys, source, points, think, dense, audit, seen=None):
    spans = _spans(source.tree, keys)
    cap = min(10 if dense else 5, image_budget(model, CFG['global_review_max_frames'])//len(spans))
    while cap >= 2:
        refs, gallery = {}, []
        for mid, v in spans:
            for t, path in spread(points[mid,v], cap):
                ref = f'F{len(gallery)+1}'
                event = _event(source.events[v], t)
                gallery.append((f'{ref} {v} {mid} {event}', path))
                refs[ref] = dict(frame=ref, video=v, event=event, mode=mid, time=t, role=role, dense=dense)
        # Compare the actual displayed timestamps after resizing. More JPEGs on
        # disk do not imply that the reviewer will see any new evidence.
        shown = {(r['mode'],r['video'],r['time']) for r in refs.values()}
        new_modes = {m for m, _, _ in shown.difference(seen or ())}
        pairs = {f'P{i}':key for i,key in enumerate(keys,1) if new_modes.intersection(key)}
        if not pairs:
            return {}, shown
        data = _inputs(role, context, profiles, pairs, refs)
        def parse(reply):
            return _parse(role, reply, pairs, refs)
        try:
            reply = await model.ask(role, data, gallery, think=think, validate=parse)
        except InvalidReply as exc:
            if exc.reply is None:
                raise
            try:
                results = _parse(role, exc.reply, pairs, refs, audit=audit)
            except ValueError:
                raise exc from None
        except VisualLimitError:
            if cap == 2:
                raise
            cap = max(2, cap//2)
            continue
        else:
            results = parse(reply)
        audit['frames'] += len(gallery)
        return results, shown
    raise ValueError('The frame budget cannot cover every segment')


def _missing(a, b):
    reason = 'Too few usable frames within the budget to show each segment before and after the change'
    return dict(a=a, b=b, dynamics='uncertain', progress='uncertain', dynamics_reason=reason,
                progress_reason=reason, evidence=[], status='Insufficient evidence. Kept the original nodes')


async def compare_batch(model, source, context, profiles, batch, think, audit, *, allow_dense=True):
    """A missing or failed second judgement must never produce an approval."""
    if 2*len(_spans(source.tree, batch)) > image_budget(model, CFG['global_review_max_frames']):
        return {key:_missing(*key) for key in batch}
    points = {span: await source.samples(*span, False) for span in _spans(source.tree, batch)}
    valid = [key for key in batch if all(len(points[p])>=2 for p in _spans(source.tree, [key]))]
    output = {key:_missing(*key) for key in batch if key not in valid}
    if not valid:
        return output
    if requests_left(model) < 2:
        raise RequestLimit('Insufficient requests to review dynamics and progress independently')
    with reserve_requests(1):
        dynamics, local_frames = await _ask(model, 'dynamics_reviewer', context, profiles, valid,
                                            source, points, think, False, audit)
    progress, task_frames = await _ask(model, 'progress_reviewer', context, profiles, valid,
                                        source, points, think, False, audit)
    # Reopen only an uncertain axis, with new frame evidence. A clear
    # disagreement cannot be overturned by voting repeatedly on the same input.
    earlier = {key:{} for key in valid}
    for role, rows, seen in (('dynamics_reviewer', dynamics, local_frames),
                             ('progress_reviewer', progress, task_frames)):
        uncertain = [key for key in valid if rows[key]['verdict']=='uncertain' and not rows[key].get('invalid')]
        if not allow_dense or not uncertain or not requests_left(model):
            continue
        focus = {}
        for span in _spans(source.tree, uncertain):
            # Keep the original points if a second decode is partial or fails.
            merged = dict(points[span])
            merged.update(await source.samples(*span, True))
            focus[span] = sorted(merged.items())
        try:
            fresh, _ = await _ask(model, role, context, profiles, uncertain, source, focus, think, True, audit, seen)
        except (ValueError, ConnectionError, OSError) as exc:
            audit.setdefault('notes', []).append('Could not finish reviewing additional frames. The result remains uncertain. '+type(exc).__name__)
            continue
        for key in fresh:
            earlier[key][role] = rows[key]
            rows[key] = fresh[key]
    for key in valid:
        d, p = dynamics[key], progress[key]
        evidence = {(e['mode'],e['video'],e['time']):e for row in (d,p) for e in row['evidence']}
        output[key] = dict(a=key[0], b=key[1], dynamics=d['verdict'], progress=p['verdict'],
                           dynamics_reason=d['reason'], progress_reason=p['reason'], conditions=p['votes'],
                           evidence=list(evidence.values()), initial=earlier[key],
                           dynamics_evidence=d['evidence'], progress_evidence=p['evidence'],
                           status='The full group review was incomplete. No change was applied')
    return output
