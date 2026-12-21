"""The model names subgoals and strategies. This module enforces interval and membership constraints."""
from copy import deepcopy
from itertools import count
from math import isfinite
from core.config import CFG


def require(flag, message):
    if not flag:
        raise ValueError(message)


def word(x):
    require(isinstance(x, str) and x.strip(), 'Names and descriptions cannot be empty.')
    return x.strip()


def partition(groups, ids):
    require(isinstance(groups, list) and groups, 'Missing mode groups.')
    members = []
    for m in groups:
        word(m['name'])
        word(m['description'])
        require(isinstance(m['ids'], list) and m['ids'], 'Each mode must have at least one member.')
        members.extend(m['ids'])
    require(sorted(members) == sorted(ids), f'Group members {members} must cover {list(ids)} exactly once.')


def stage_ranges(stages, ranges):
    require(isinstance(stages, list) and stages, 'Each task must contain at least one stage.')
    pos = {v: a for v, (a, _) in ranges.items()}
    rows = []
    for i, stage in enumerate(stages):
        word(stage['name'])
        word(stage['goal'])
        ends = stage['ends']
        require(isinstance(ends, dict) and ends, 'The stage is missing its end times.')
        row = {}
        for v, val in ends.items():
            require(v in pos, f'Video {v} is outside the current branch.')
            a, b = pos[v], ranges[v][1]
            t = float(val)
            last = not any(v in s['ends'] for s in stages[i+1:])
            require(isfinite(t) and t <= b+0.5, f'The end time {t} for {v} exceeds the parent stage end time of {b}.')
            if last:
                require(abs(b-t) <= 0.5, f'The final segment of {v} must end at {b}.')
                t = b
            require(a < t <= b, f'The end time {t} for {v} must be greater than {a} and at most {b}.')
            row[v] = a, t
            pos[v] = t
        rows.append(row)
    require(all(pos[v] == b for v, (_, b) in ranges.items()), 'One or more videos are missing.')
    return rows


def layout(plan, durations):
    seen, rows = set(), {}
    for task in plan['tasks']:
        word(task['name'])
        word(task['description'])
        ids = sorted(set().union(*(s['ends'] for s in task['stages'])))
        require(ids and set(ids) <= durations.keys() and not seen.intersection(ids), 'Found duplicate or unknown video IDs across tasks.')
        seen.update(ids)
        intervals = stage_ranges(task['stages'], {v:(0,durations[v]) for v in ids})
        for s, spans in zip(task['stages'], intervals):
            rows[f'S{len(rows)+1}'] = dict(task=task['name'],name=s['name'],goal=s['goal'],spans=spans)
    require(seen == durations.keys(), f'Not all videos are covered. Expected {list(durations)}.')
    return rows


def mode_layout(groups, rows):
    require(groups.keys() == rows.keys(), f'Provide one set of mode groups for each stage in {list(rows)}.')
    parents = {}
    for sid, row in rows.items():
        partition(groups[sid], row['spans'])
        for m in groups[sid]:
            parents[f'M{len(parents)+1}'] = dict(stage=row['name'],name=m['name'],description=m['description'],
                                              spans={v:row['spans'][v] for v in m['ids']})
    return parents


def _builder(groups, children, evidence, events, *, partial=False, offset=0, max_depth=None):
    limit = CFG['max_depth'] if max_depth is None else max_depth
    stage_ids, mode_ids = count(1), count(1)
    substage_ids, submode_ids = count(offset+1), count(offset+1)

    def build(stages, limits, depth):
        require(depth <= limit, 'The hierarchy exceeds the configured maximum depth.')
        require(depth == 1 or len(stages) >= 2, 'Expanding a mode requires at least two subgoals.')
        result = []
        for s, spans in zip(stages, stage_ranges(stages, limits)):
            sid = f'S{next(stage_ids)}' if depth==1 else f'SubS{next(substage_ids)}'
            variants = groups[sid] if depth==1 else s['modes']
            partition(variants, spans)
            modes = []
            for m in variants:
                mid = f'M{next(mode_ids)}' if depth==1 else f'SubM{next(submode_ids)}'
                segments = []
                for v in m['ids']:
                    a, b = spans[v]
                    times = [t for t in evidence[v] if a <= t < b]
                    inside = [e for e in events[v] if e['end']>a and e['start']<b]
                    reason = ' → '.join(e['action'] for e in (inside if len(inside)<=3 else [inside[0],inside[-1]]))
                    marked = sorted(set([times[0],times[len(times)//2],times[-1]])) if times else []
                    segments.append(dict(video_id=v, start=a, end=b, evidence=marked,
                                         reason=reason or m['description'],
                                         uncertain=not times or any(e.get('uncertain') for e in inside)))
                sub = children.get(mid, []) if depth==1 else m.get('stages', [])
                child_limits = {v:spans[v] for v in m['ids']}
                if sub and partial:
                    active = set().union(*(step['ends'] for step in sub))
                    require(active and active <= child_limits.keys(), 'Substage members must belong to the parent mode.')
                    child_limits = {v:span for v,span in child_limits.items() if v in active}
                child = build(sub, child_limits, depth+1) if sub else []
                modes.append(dict(id=mid, name=m['name'], description=m['description'], segments=segments, stages=child))
            result.append(dict(id=sid, name=s['name'], goal=s['goal'], modes=modes))
        return result

    return build


def make_tree(plan, groups, children, durations, evidence, events):
    rows = layout(plan, durations)
    parents = mode_layout(groups, rows)
    require(children.keys() <= parents.keys(), 'The subtree references an unknown parent mode.')
    build = _builder(groups, children, evidence, events)
    result = []
    for i, task in enumerate(plan['tasks']):
        ids = sorted(set().union(*(s['ends'] for s in task['stages'])))
        result.append(dict(id=f'T{i+1}', name=task['name'],description=task['description'],video_ids=ids,
                           stages=build(task['stages'], {v:(0,durations[v]) for v in ids}, 1)))
    return result


def subtree_builder(evidence, events, offset=0, *, max_depth=None):
    """Use one ID sequence for all branches, including partially expanded parents."""
    return _builder({}, {}, evidence, events, partial=True, offset=offset, max_depth=max_depth)


def walk(stages):
    for s in stages:
        for m in s['modes']:
            for seg in m['segments']:
                yield s, m, seg
            yield from walk(m['stages'])


def slices(stages, v):
    return sorted(((s,m,seg) for s in stages for m in s['modes']
                   for seg in m['segments'] if seg['video_id']==v),key=lambda x:x[2]['start'])


def move_boundary(tasks, video, stage, end, *, manual=True):
    """Modify adjacent intervals including the touching leaves, without crossing another boundary."""
    require(isfinite(end), 'Time must be a finite number of seconds.')

    def edges(item, side):
        _, mode, seg = item
        yield seg
        if mode['stages']:
            sub = slices(mode['stages'], video)
            if sub:
                yield from edges(sub[-1 if side=='end' else 0], side)

    def find(stages):
        items = slices(stages, video)
        for i, item in enumerate(items):
            s, mode, seg = item
            if s['id']==stage:
                require(i+1<len(items), 'The video or parent stage determines the end of the final segment.')
                left = list(edges(item,'end'))
                right = list(edges(items[i+1],'start'))
                require(left[-1]['start']+0.04 < end < right[-1]['end']-0.04, 'Keep the boundary within the adjacent substages.')
                for group, side in ((left,'end'),(right,'start')):
                    for part in group:
                        part[side] = end
                        part['evidence'] = [t for t in part['evidence'] if part['start']<=t<part['end']]
                        if not part['evidence']:
                            part['evidence'] = [(part['start']+part['end'])/2]
                        if manual:
                            part['edited'] = True
                return True
            if find(mode['stages']):
                return True
        return False
    require(any(find(task['stages']) for task in tasks), 'Stage not found.')
