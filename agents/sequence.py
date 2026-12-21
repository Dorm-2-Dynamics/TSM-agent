"""Stage and mode inference sees ordered evidence. Clocks stay in the local index."""
from bisect import bisect_left
from copy import deepcopy

import re
from agents.observer import spread
from core.tree import require, word


def event_id(n):
    return f'E{n}'


def ordinal(key):
    require(isinstance(key, str) and re.fullmatch(r'E[1-9][0-9]{0,7}', key),
            f'Use an observed event ID. Received {str(key)[:25]}')
    return int(key[1:])


def _stage_end(key, start, total):
    """Explain the failed constraint without guessing a replacement cut."""
    try:
        end = ordinal(key)
    except ValueError:
        error = 'Invalid event ID format'
    else:
        if start < end <= total:
            return end
        if end > total:
            error = f'{key} does not exist'
        else:
            error = f'{key} repeats endpoint {event_id(start)}' if end == start else (
                f'{key} precedes endpoint {event_id(start)}')
    if start == total:
        raise ValueError(f'{error}. Video already covered through the final event {event_id(total)}. Please omit it or revise the preceding cut')
    raise ValueError(f'{error}. Use {event_id(start+1)} to {event_id(total)}')


def stage_index(plan, observations):
    """Validate coverage in event space. Different videos need not share any positions."""
    used, rows = set(), {}
    require(isinstance(plan['tasks'], list) and plan['tasks'], 'A nonempty task list is required')
    for task_no, task in enumerate(plan['tasks'], 1):
        word(task['name'])
        word(task['description'])
        pos, errors = {}, {}
        require(isinstance(task['stages'],list) and task['stages'],'The task has no stages')
        for stage_no, stage in enumerate(task['stages'], 1):
            where = f'Task {task_no}, Stage {stage_no}'
            through = stage['through']
            require(isinstance(through,dict) and through, f'{where} needs member IDs and their final event IDs')
            spans = {}
            for v,key in through.items():
                require(v in observations and v not in used, f'{where} references video {v}, which is unknown or already belongs to another task')
                if v in errors:
                    continue  # Later cuts for this video depend on its first invalid cut.
                start = pos.get(v,0)
                try:
                    end = _stage_end(key, start, len(observations[v]))
                except ValueError as exc:
                    errors[v] = f'Stage {stage_no} through.{v} {exc}'
                    continue
                spans[v] = [event_id(i) for i in range(start+1,end+1)]
                pos[v] = end
            rows[f'S{len(rows)+1}'] = dict(task=task['name'],name=word(stage['name']),
                                          goal=word(stage['goal']),spans=spans)
        for v,n in pos.items():
            if n != len(observations[v]) and v not in errors:
                errors[v] = f'{v} covers only through {event_id(n)}. End at {event_id(len(observations[v]))}'
        if errors:
            # The retry message has a limited length. Report independent failures together.
            detail = '. '.join(list(errors.values())[:3])
            raise ValueError(f'Task {task_no} has invalid endpoints. {detail}. Advance each video strictly. Omit videos with no new events and remove empty stages.')
        used.update(pos)
    require(used==observations.keys(),f'Missing videos {sorted(observations.keys()-used)}')
    return rows


def timed_plan(plan, events):
    """Map inclusive event IDs to the original, per-video exclusive end time."""
    result = deepcopy(plan)
    for task in result['tasks']:
        for stage in task['stages']:
            stage['ends'] = {v:events[v][ordinal(key)-1]['end']
                             for v,key in stage.pop('through').items()}
    return result


def pictures(v, frames, events, limit, rows=None, *, keys=None):
    """Represent operations in sequence, avoiding oversampling long waits."""
    timestamps = [t for t,_ in frames]
    focus = set()
    if rows:
        for row in rows.values():
            ids = row['spans'].get(v,[])
            if ids:
                focus.update([ids[0],ids[-1]])
    primary, others, available = [], [], []
    for i,event in enumerate(events,1):
        key = event_id(i)
        if keys is not None and key not in keys:
            continue
        left = bisect_left(timestamps,event['start'])
        right = bisect_left(timestamps,event['end'])
        if left==right:
            continue
        mid = (left+right-1)//2
        primary.append((mid,key))
        available.extend((i,key) for i in range(left,right))
        if key in focus:
            others.extend([(left,key),(right-1,key)])
    samples = sorted(set(primary+others))
    if len(samples) < limit:
        # Preserve the event representatives. Spend spare slots on the actual
        # sequence, including the interior of a single long observation.
        used = set(samples)
        samples = sorted(samples + spread([p for p in available if p not in used], limit-len(samples)))
    if len(samples)>limit and focus:
        priority = sorted(set(others))
        keep = spread(priority,limit)
        remaining = [p for p in primary if p not in keep]
        samples = sorted(keep+spread(remaining,limit-len(keep)))
    return [(f'{v} {key}',frames[i][1]) for i,key in spread(samples,limit)]
