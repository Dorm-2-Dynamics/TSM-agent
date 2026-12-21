"""Keep label evidence scoped to the branch, video and interval being checked."""
import re
from collections import defaultdict

from core.tree import require, word


def _branches(stages, ancestors):
    # Each video can skip a stage or use a different mode of that stage.
    paths = defaultdict(list)
    for stage in stages:
        for mode in stage['modes']:
            for seg in mode['segments']:
                paths[seg['video_id']].append((seg['start'], mode['id']))
    paths = {v: [mid for _, mid in sorted(row)] for v, row in paths.items()}
    for stage in stages:
        for mode in stage['modes']:
            # Mixed-task results add a task prefix to semantic node IDs.
            sid, mid = stage['id'], mode['id']
            if re.fullmatch(r'(?:T\d+)?SubS\d+', sid) and re.fullmatch(r'(?:T\d+)?SubM\d+', mid):
                yield stage, mode, ancestors, paths
            yield from _branches(mode['stages'], ancestors + [dict(stage=sid, mode=mid)])


def _interval_events(events, start, end):
    """Only send event fields, never the video key or arbitrary saved metadata."""
    relevant = []
    for i, event in enumerate(events, 1):
        a, b = event['start'], event['end']
        if b <= start or a >= end:
            continue
        item = dict(id=f'E{i}', start=a, end=b, partial=a < start or b > end)
        for key in ('action', 'before', 'after', 'uncertain'):
            if key in event:
                item[key] = event[key]
        relevant.append(item)
    return relevant


async def check_labels(model, tasks, events):
    aliases = {video: f'V{i}' for i, video in enumerate(events, 1)}
    nodes, comparisons = {}, []
    for task in tasks:
        for s, m, ancestors, paths in _branches(task['stages'], []):
            nodes[s['id']] = (s,'goal')
            nodes[m['id']] = (m,'description')
            row = dict(stage=[s['id'], s['name'], s['goal']],
                       mode=[m['id'], m['name'], m['description']],
                       parent=ancestors[-1]['mode'] if ancestors else None,
                       ancestors=ancestors, events=[], evidence=[])
            for seg in m['segments']:
                v, a, b = seg['video_id'], seg['start'], seg['end']
                records = _interval_events(events[v], a, b)
                row['events'].append([e['action'] for e in records if not e['partial']])
                row['evidence'].append(dict(video=aliases[v], start=a, end=b, path=paths[v],
                                            events=records))
            comparisons.append(row)
    if not comparisons:
        return []
    # Enforce the same-branch constraint locally too. A model can still cite
    # another branch as its reason even when the prompt forbids doing so.
    pair = {r['mode'][0]:r['stage'][0] for r in comparisons}
    allowed = {}
    for r in comparisons:
        common = set.intersection(*(set(e['path']) for e in r['evidence']))
        scope = common | {pair[mid] for mid in common if mid in pair}
        scope.update(k for ancestor in r['ancestors'] for k in ancestor.values())
        for key in (r['stage'][0],r['mode'][0]):
            allowed.setdefault(key,set(scope)).intersection_update(scope)
            allowed[key].add(key)
    def validate(result):
        require(isinstance(result['fixes'],list),'fixes must be a list')
        seen=set()
        for fix in result['fixes']:
            require(fix['id'] in nodes and fix['id'] not in seen,'Invalid node ID')
            seen.add(fix['id'])
            for field in ('name','description','reason'):
                word(fix[field])
    report = await model.ask('labels', comparisons, validate=validate)
    audit = []
    for fix in report['fixes']:
        cited = set(re.findall(r'(?<![A-Za-z0-9])(?:T\d+)?Sub[SM]\d+',
                               ' '.join(fix[k] for k in ('reason','name','description'))))
        if not cited <= allowed[fix['id']]:
            continue
        node, field = nodes[fix['id']]
        if (node['name'],node[field]) == (fix['name'],fix['description']):
            continue
        audit.append(dict(original=[node['name'],node[field]],**fix))
        node['name'] = fix['name']
        node[field] = fix['description']
    return audit
