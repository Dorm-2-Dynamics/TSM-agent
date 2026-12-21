import math
from agents.sampling import sample
from core.qwen_client import image_budget


def spread(rows, n):
    if len(rows) <= n:
        return list(rows)
    return [rows[round(i*(len(rows)-1)/max(1, n-1))] for i in range(n)]


def labels(alias, frames):
    return [(f'{alias} {t:.3f}s', path) for t, path in frames]


def normalize_events(raw, start, end):
    if not raw['events'] or not isinstance(raw['events'], list):
        raise ValueError('A nonempty sequence of events is required')
    pos = start
    out = []
    for i, e in enumerate(raw['events']):
        stop = end if i == len(raw['events'])-1 else float(e['end'])
        if not pos < stop <= end or not math.isfinite(stop):
            raise ValueError('Event times must increase strictly and stay within the window')
        out.append(dict(start=pos, end=stop, action=str(e['action']), before=str(e['before']),
                        after=str(e['after']), uncertain=bool(e.get('uncertain'))))
        pos = stop
    return out


def sample_windows(length, quality):
    n = max(1, math.ceil(length*quality['fps']/180))
    for i in range(n):
        yield round(i*length/n, 4), round((i+1)*length/n, 4)


async def observe(model, path, length, quality, frame_dir):
    events, frames, tasks = [], [], []
    for a,b in sample_windows(length, quality):
        fps = min(quality['fps'], image_budget(model, 180) / (b-a))
        samples = await sample(path, frame_dir, a, b, fps, quality['width'])
        data = dict(start=a, end=b, previous=events[-2:])
        result = await model.ask('observer', data, labels('V', samples),
                                 validate=lambda x: normalize_events(x, a, b))
        events.extend(normalize_events(result, a, b))
        frames.extend(samples)
        tasks.append(result.get('task',''))
    events[-1]['end'] = length
    return dict(task='. '.join(dict.fromkeys(tasks)), events=events), frames
