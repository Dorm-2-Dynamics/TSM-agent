"""Legal edits to the task tree. All intervals and memberships come from the input."""
from collections import defaultdict
from copy import deepcopy
from itertools import combinations
from math import isfinite

from core.tree import require


class Index:
    """Index one task, including videos that stop at a partly expanded parent."""

    def __init__(self, task, durations):
        self.task = task
        self.durations = durations
        self.modes, self.stage, self.chains, self.parts = {}, {}, {}, {}
        self.leaves = {v: [] for v in task['video_ids']}
        self.pairs = {}
        seen = set()

        def visit(stages, limits, path):
            pos = {v: a for v, (a, _) in limits.items()}
            counts = defaultdict(int)
            siblings = []
            for stage in stages:
                sid = stage['id']
                require(sid not in seen and stage['modes'], 'Duplicate or empty stage')
                seen.add(sid)
                members = set()
                for mode in stage['modes']:
                    mid = mode['id']
                    require(mid not in seen and mode['segments'], 'Duplicate or empty mode')
                    seen.add(mid)
                    self.modes[mid], self.stage[mid] = mode, stage
                    self.chains[mid] = path + [mid]
                    spans = self.parts[mid] = {}
                    siblings.append(mid)
                    for seg in mode['segments']:
                        v, a, b = seg['video_id'], seg['start'], seg['end']
                        require(v in pos and v not in members and a == pos[v] and
                                isfinite(b) and a < b <= limits[v][1], 'Duplicate video member or discontinuous interval')
                        require(all(a <= t < b for t in seg.get('evidence', [])), 'Evidence lies outside the segment')
                        pos[v], spans[v] = b, seg
                        counts[v] += 1
                        members.add(v)
                    children = mode['stages']
                    active = {p['video_id'] for s in children for m in s['modes'] for p in m['segments']}
                    require(active <= spans.keys(), 'Substage members fall outside the parent group')
                    for v in spans.keys() - active:
                        self.leaves[v].append(mid)
                    if children:
                        visit(children, {v: (p['start'], p['end']) for v, p in spans.items()
                                         if v in active}, self.chains[mid])
            for v, (_, end) in limits.items():
                require(pos[v] == end and (not path or counts[v] >= 2), 'The path is incomplete or has only one substage')
            # A parent merge can leave two disjoint child sequences side by side.
            # Only whole single-mode stages can be re-aligned across such sequences.
            for a, b in combinations(siblings, 2):
                if self.stage[a] is self.stage[b] or (
                    len(self.stage[a]['modes']) == len(self.stage[b]['modes']) == 1
                    and self.parts[a].keys().isdisjoint(self.parts[b])
                ):
                    self.pairs[a, b] = dict(relation='parallel', videos=list(self.parts[a])+list(self.parts[b]))

        visit(task['stages'], {v: (0, durations[v]) for v in self.leaves}, [])
        for v, route in self.leaves.items():
            for a, b in zip(route, route[1:]):
                self.pairs.setdefault((a, b), dict(relation='adjacent', videos=[]))['videos'].append(v)

    def pair(self, source, target):
        pair = self.pairs.get((source, target)) or self.pairs.get((target, source))
        require(pair, 'Choose a listed pair of parallel or consecutive modes from the same task')
        return pair

    def affected(self, edit):
        a, b = edit['source'], edit['target']
        if edit['kind'] == 'parallel':
            return [(mid, v) for mid in (a, b) for v in self.parts[mid]]
        return [(mid, v) for mid in (a, b) for v in self.pair(a, b)['videos']]

    def validate(self, edit):
        a, b, kind = edit['source'], edit['target'], edit['kind']
        pair = self.pair(a, b)
        require(kind in ('parallel', 'absorb', 'serial') and
                (kind == 'parallel') == (pair['relation'] == 'parallel'), 'The merge type conflicts with the observed path')
        if kind == 'serial':
            # Renaming a shared survivor would also alter unexamined trajectories.
            require(self.parts[b].keys() == set(pair['videos']),
                    'A serial merge requires a new name and adjacency for every video in the target mode')

    def apply(self, edits):
        """Commit a non-overlapping batch on a private copy. Never mutate a rejected edit."""
        state = Index(deepcopy(self.task), self.durations)
        occupied, involved = set(), set()
        for edit in edits:
            state.validate(edit)
            a, b = edit['source'], edit['target']
            touched = set(state.affected(edit))
            require(occupied.isdisjoint(touched), 'A segment can participate in only one merge per round')
            # Nonlocal changes to an ancestor would invalidate the other comparison.
            for mid in (a, b):
                require(all(old not in self.chains[mid][:-1] and mid not in self.chains[old][:-1]
                            for old in involved), 'An ancestor and its descendant cannot both change in the same round')
            occupied.update(touched)
            involved.update((a, b))
        for edit in edits:
            a, b = edit['source'], edit['target']
            src, dst = state.modes[a], state.modes[b]
            if edit['kind'] == 'parallel':
                dst['segments'].extend(src['segments'])
                dst['stages'].extend(src['stages'])
                src['segments'] = []
            else:
                for v in state.pair(a, b)['videos']:
                    state._join(v, a, b)
            if edit['kind'] != 'absorb':
                dst.update(name=edit['name'], description=edit['description'])
                if state.stage[a] is not state.stage[b] and len(state.stage[b]['modes']) == 1:
                    state.stage[b].update(name=edit['name'], goal=edit['description'])
        _normalize(state.task['stages'])
        checked = Index(state.task, self.durations)
        require(sum(map(len, checked.parts.values())) < sum(map(len, self.parts.values()))
                or len(checked.modes) < len(self.modes), 'The merge did not reduce the number of nodes or segments')
        return checked

    def _join(self, v, a, b):
        """Transfer one leaf to its touching neighbour, including across ancestor boundaries."""
        src, dst = self.parts[a][v], self.parts[b][v]
        left = src['end'] == dst['start']
        require(left or src['start'] == dst['end'], 'The segments are not adjacent')
        side, other = ('start', 'end') if left else ('end', 'start')
        self.modes[a]['segments'].remove(src)
        for mid in self.chains[a][:-1]:
            if mid not in self.chains[b]:
                part = self.parts[mid][v]
                require(part[other] == src[other], 'The source segment is not at the edge of its parent path')
                part[other] = src[side]
                part['evidence'] = [t for t in part.get('evidence', []) if part['start'] <= t < part['end']]
                part.pop('reason', None)  # Rebuild from the surviving children, bottom up.
        for mid in self.chains[b]:
            if mid not in self.chains[a]:
                part = self.parts[mid][v]
                require(part[side] == src[other], 'The target segment is not at the edge of its parent path')
                part[side] = src[side]
                part['evidence'] = sorted(set(part.get('evidence', []) + src.get('evidence', [])))
                part['uncertain'] = bool(part.get('uncertain') or src.get('uncertain'))
                reasons = [src.get('reason'), part.get('reason')]
                part['reason'] = ' → '.join(filter(None, reasons if left else reversed(reasons)))


def _normalize(stages):
    """Prune empty slots and fold a sole terminal child back into its parent per video."""
    for s in stages:
        s['modes'][:] = [m for m in s['modes'] if m['segments']]
        for mode in s['modes']:
            children = mode['stages']
            if not children:
                continue
            _normalize(children)
            parts = {p['video_id']: p for p in mode['segments']}
            paths = defaultdict(list)
            for child in children:
                for m in child['modes']:
                    for p in m['segments']:
                        paths[p['video_id']].append((m, p))
            for v, route in paths.items():
                parent = parts[v]
                if 'reason' not in parent:
                    parent['reason'] = ' → '.join(p.get('reason') or m['description'] for m, p in route)
                    if not parent.get('evidence'):
                        parent['evidence'] = sorted({t for _, p in route for t in p.get('evidence', [])})
                if len(route) == 1:
                    only, seg = route[0]
                    # Do not discard a sole child's valid descendants.
                    require(not any(p['video_id'] == v for sub in only['stages']
                                    for m in sub['modes'] for p in m['segments']),
                            'A deeper valid path remains. Kept the original structure')
                    require((seg['start'], seg['end']) == (parent['start'], parent['end']), 'The child segments provide incomplete coverage')
                    parent.update(reason=seg.get('reason', parent.get('reason', '')),
                                  evidence=sorted(set(parent.get('evidence', []) + seg.get('evidence', []))),
                                  uncertain=bool(seg.get('uncertain') or parent.get('uncertain')))
                    only['segments'].remove(seg)
            for child in children:
                child['modes'][:] = [m for m in child['modes'] if m['segments']]
            children[:] = [c for c in children if c['modes']]
    stages[:] = [s for s in stages if s['modes']]
    # Disjoint subtrees brought together by a parallel merge may interleave.
    # Stable topological order must respect every observed video, never ID order.
    dependencies = {s['id']: set() for s in stages}
    paths = defaultdict(list)
    for s in stages:
        for m in s['modes']:
            for p in m['segments']:
                paths[p['video_id']].append((p['start'], s['id']))
    for records in paths.values():
        route = [sid for _, sid in sorted(records)]
        for a, b in zip(route, route[1:]):
            dependencies[b].add(a)
    placed, order = set(), []
    while len(order) < len(stages):
        ready = next((s for s in stages if s['id'] not in placed and dependencies[s['id']] <= placed), None)
        require(ready is not None, 'Parallel alignment would reverse the order of at least one path')
        order.append(ready)
        placed.add(ready['id'])
    stages[:] = order
