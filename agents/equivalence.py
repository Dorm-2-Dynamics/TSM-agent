"""A read-only projection of the tree. No time range is rewritten here."""
from itertools import combinations, product

from core.tree import require


def pair(a, b):
    return tuple(sorted((a, b)))


def comparisons(groups, classes, checked):
    """Expand overlapping hypotheses to direct tests, never transitive approvals."""
    components, priority = [], {}
    for proposed in groups:
        ids = proposed['ids']
        for a, b in combinations(ids, 2):
            priority[pair(a, b)] = None
        joined = set(ids)
        for members in components[:]:
            if members & joined:
                joined.update(members)
                components.remove(members)
        components.append(joined)
    # A new comparison with one member of a class needs direct comparisons
    # with the other members as well, including classes from earlier rounds.
    for members in classes:
        hits = [c for c in components if c.intersection(members)]
        if hits:
            for c in hits:
                components.remove(c)
            components.append(set(members).union(*hits))
    for group in components:
        for key in combinations(sorted(group), 2):
            priority[key] = None
    return [key for key in priority if key not in checked]


def _cluster(previous, checked, allowed):
    """Join two entire blocks only if every cross pair has positive evidence."""
    groups = {m: tuple(group) for group in previous for m in group}
    for a, b in checked:
        x, y = groups[a], groups[b]
        if x == y or not all(allowed(pair(i, j)) for i, j in product(x, y)):
            continue
        merged = tuple(sorted(x+y))
        for mid in merged:
            groups[mid] = merged
    return list(dict.fromkeys(groups.values()))


def _lookup(groups):
    return {mid: group for group in groups for mid in group}


def _undo(groups, conflicts):
    # Evict only the conflicting members. Another fully checked subset can
    # legitimately share the same mechanism at a different progress state.
    remaining = []
    for group in groups:
        kept = tuple(m for m in group if m not in conflicts)
        if kept:
            remaining.append(kept)
        remaining.extend((m,) for m in group if m in conflicts)
    return remaining


class Projection:
    def __init__(self, index, boundaries=()):
        self.index = index
        self.nodes = [(m,) for m in index.modes]
        self.dynamics = list(self.nodes)
        self.checked = {}
        self.denied = set()
        self.progress_cuts = set()
        for v,t in boundaries:
            if v not in index.leaves:
                continue
            previous = [m for m,parts in index.parts.items() if v in parts and parts[v]['end']==t]
            following = [m for m,parts in index.parts.items() if v in parts and parts[v]['start']==t]
            self.progress_cuts.update(pair(a,b) for a,b in product(previous,following))
        self.invalid = set()
        self.labels = {}

    def propose(self):
        """Dynamics may be reused at distinct progress states. The converse is unsafe."""
        def compatible(key):
            return (key in self.checked and key not in self.invalid and
                    self.checked[key]['dynamics'] == 'same')

        # Prefer a verified same-progress pair to a dynamics-only link when
        # other comparisons in an overlapping candidate set disagree.
        ordered = sorted(self.checked, key=lambda k:self.checked[k]['progress'] != 'same')
        dynamics = _cluster(self.dynamics, ordered, compatible)
        types = _lookup(dynamics)

        def equivalent(key):
            a, b = key
            # Parent/descendant evidence is physically overlapping on the
            # same recording. Do not conflate a whole with its own subinterval.
            return (compatible(key) and key not in self.denied and key not in self.progress_cuts and types[a] == types[b]
                    and self.checked[key]['progress'] == 'same'
                    and a not in self.index.chains[b] and b not in self.index.chains[a])

        nodes = _cluster(self.nodes, self.checked, equivalent)
        return dynamics, nodes

    def commit(self, dynamics, nodes, checks):
        """Only a validated whole-group judgement may change shared node identities."""
        blocked, incompatible = set(), set()
        labels = {}
        groups = {k: g for k, g in enumerate(nodes) if len(g) > 1}
        require(checks.keys() == groups.keys(), 'Global check must cover every proposed shared node')
        for k, group in groups.items():
            row = checks[k]
            if row['decision'] == 'confirm':
                labels[group] = (row['name'], row['description'])
            else:
                blocked.update(group)
                self.denied.update(combinations(group, 2))
                if row['decision'] == 'incompatible':
                    incompatible.update(group)
                    self.invalid.update(combinations(group, 2))
        # Keep untouched classes, but never leave a node spanning two types.
        self.dynamics = _undo(dynamics, incompatible)
        self.nodes = _undo(nodes, blocked)
        self.labels = labels
        self.update_status()

    def update_status(self):
        nodes, types = _lookup(self.nodes), _lookup(self.dynamics)
        for key, row in self.checked.items():
            a, b = key
            if nodes[a] == nodes[b]:
                status = 'The modes share a graph node and dynamics class but retain separate time intervals'
            elif key in self.invalid:
                status = 'Global check found conflicting dynamics. Sharing was revoked'
            elif key in self.denied:
                status = 'Global check failed. Kept separate nodes'
            elif key in self.progress_cuts:
                status = 'An independently verified progress boundary requires separate nodes' + ('. The nodes share only the dynamics class' if types[a]==types[b] else '')
            elif types[a] == types[b]:
                if row['progress'] == 'different':
                    status = 'Dynamics match but progress differs. The nodes share only the dynamics class'
                elif row['progress'] == 'uncertain':
                    status = 'Progress evidence is insufficient. The nodes share only the dynamics class'
                else:
                    status = 'Group membership or hierarchy is incompatible. The nodes share only the dynamics class'
            elif row['dynamics'] == 'different':
                status = 'Dynamics differ. Kept separate nodes'
            elif row['dynamics'] == 'uncertain':
                status = 'Insufficient evidence for matching dynamics. Kept separate nodes'
            else:
                status = 'Group evidence is incomplete. Kept separate nodes'
            row['status'] = status

    def mapping(self):
        task = self.index.task['id']
        dynamics = {m: f'{task}D{i}' for i, group in enumerate(self.dynamics, 1) for m in group}
        result = {}
        for i, group in enumerate(self.nodes, 1):
            node = self.index.modes[group[0]]
            name, desc = self.labels[group] if len(group)>1 else (node['name'], node['description'])
            require(len({dynamics[m] for m in group}) == 1, 'A shared node spans multiple dynamics classes')
            for mid in group:
                result[mid] = dict(node_id=f'{task}G{i}', dynamics_id=dynamics[mid], name=name, description=desc)
        require(result.keys() == self.index.modes.keys(), 'The global mapping is missing original modes')
        return result
