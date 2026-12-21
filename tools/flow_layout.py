"""Layered left-to-right layout for a set of observed trajectories.

An integer vertex is either a real node (in encounter order), or a private
waypoint for an edge that skips one or more columns. Nothing here assumes
that two occurrences of the same node are at the same step of a video.
"""

from __future__ import annotations

from collections import defaultdict
from math import isfinite
from statistics import mean


def _rank(count, edges):
    """Break only DFS back edges, then use longest forward path distances."""
    successors = [[] for _ in range(count)]
    for a, b in edges:
        successors[a].append(b)
    active, visited, order, returns = set(), set(), [], set()
    for i in range(count):
        if i in visited:
            continue
        stack = [(i, iter(successors[i]))]
        visited.add(i)
        active.add(i)
        while stack:
            a, it = stack[-1]
            b = next(it, None)
            if b is None:
                active.remove(a)
                order.append(a)
                stack.pop()
            elif b in active:
                returns.add((a, b))
            elif b not in visited:
                visited.add(b)
                active.add(b)
                stack.append((b, iter(successors[b])))
    ranks = [0] * count
    for a in reversed(order):
        for b in successors[a]:
            if (a, b) not in returns:
                ranks[b] = max(ranks[b], ranks[a] + 1)
    return ranks, returns


def _order(columns, left, right):
    """Barycentre sweeps; retain the best order, preferring input order on ties."""
    def positions():
        return {n: k for col in columns for k, n in enumerate(col)}

    def score():
        pos = positions()
        crossings = distance = 0
        for col in columns:
            # Edges with a common endpoint are not crossings.
            prev = []
            for a in col:
                for b in right[a]:
                    crossings += sum(p > pos[b] for p in prev)
                    distance += abs(pos[b] - pos[a])
                prev.extend(pos[b] for b in right[a])
        return crossings, distance

    best, best_score = columns, score()
    if not best_score[0]:
        return best
    columns = [col[:] for col in columns]
    for neighbors, sequence in [(left, columns), (right, columns[::-1])] * 3:
        pos = positions()
        for col in sequence:
            col.sort(key=lambda v: mean(pos[w] for w in neighbors[v]) if neighbors[v] else pos[v])
            pos.update({n: k for k, n in enumerate(col)})
        current = score()
        if current < best_score:
            best, best_score = [col[:] for col in columns], current
            if not current[0]:
                break
    return best


def _centers(columns, count, h, gap, left, right):
    # Reserve slim lanes for long edges instead of entire empty node boxes.
    height = {v: h if v < count else 8.0 for col in columns for v in col}
    offsets, extent = {}, []
    for col in columns:
        y = 0
        for k, v in enumerate(col):
            if k:
                y += max(21.0, gap * .6) if max(v, col[k-1]) >= count else gap
            offsets[v] = y + height[v]/2
            y += height[v]
        extent.append(y)
    band = max(extent)
    centers = {v: offsets[v] + (band-size)/2
               for col, size in zip(columns, extent) for v in col}
    # Keep parallel branches straight when a shorter one ends with waypoints.
    # A single extra bypass should consume only its own narrow lane.
    template, _ = max(zip(columns, extent), key=lambda pair: (
        sum(v < count for v in pair[0]), pair[1]))
    lanes = [centers[v] for v in template if v < count]
    if h >= 8 and len(lanes) > 1:
        for col in columns:
            if len(col) == len(lanes):
                centers.update(zip(col, lanes))
    # Relax sparse interior columns towards their neighbours. In offset
    # coordinates non-overlap is equivalent to nondecreasing displacement.
    for _ in range(4):
        for col, size in zip(columns, extent):
            if size == band or len(col) == 1 or len(col) == len(lanes):
                continue
            blocks = []
            for v in col:
                adj = left[v] + right[v]
                target = mean(centers[w] for w in adj) if adj else centers[v]
                blocks.append(([v], target - offsets[v]))
                while len(blocks) >= 2 and blocks[-2][1] > blocks[-1][1]:
                    b, y = blocks.pop()
                    a, x = blocks.pop()
                    blocks.append((a + b, (x*len(a) + y*len(b)) / (len(a)+len(b))))
            for block, dy in blocks:
                for v in block:
                    centers[v] = offsets[v] + min(band-size, max(0, dy))
    return band, centers


def _ports(neighbors, centers, h):
    """Separate arrows at a split/join, ordered by the opposite endpoint."""
    ports = {}
    for v, adj in neighbors.items():
        n = len(adj)
        for i, w in enumerate(sorted(adj, key=centers.get)):
            dy = (i - (n-1)/2) * min(18, .51*h/max(1, n-1))
            ports[v, w] = centers[v] + dy
    return ports


def _point(x, y):
    return f"{x:.3f} {y:.3f}"


def _return_path(x, y, u, v, lane, side, turn):
    """Round four corners in the whitespace outside the node columns."""
    r = min(9, turn*.45)
    a, b = x+turn, u-turn
    pt = _point
    return " ".join([
        "M", pt(x, y), "C", pt(a, y), pt(a, y), pt(a, y+side*r),
        "L", pt(a, lane-side*r), "C", pt(a, lane), pt(a, lane), pt(a-r, lane),
        "L", pt(b+r, lane), "C", pt(b, lane), pt(b, lane), pt(b, lane-side*r),
        "L", pt(b, v+side*r), "C", pt(b, v), pt(b, v), pt(u, v),
    ])


def _curve(segments, index, occupied):
    """Route through the private waypoints. Choose a free label site near mid-edge."""
    parts, candidates = [], []
    for i, (x, y, u, v) in enumerate(segments):
        parts.extend(("L" if i else "M", _point(x, y)))
        mid = (x+u)/2
        parts.extend(("C", _point(mid, y), _point(mid, v), _point(u, v)))
        if i:
            candidates.append(((segments[i-1][2]+x)/2, y))
        for t in (.5, .42, .58, .34, .66, .27, .73, .20, .80, .14, .86, .09, .91, .05, .95):
            # Cubic Bezier with horizontal endpoint tangents.
            px = x + (u-x) * t*(1.5 + t*(t-1.5))
            py = y + (v-y) * t*t*(3-2*t)
            if x+18 <= px <= u-18:
                candidates.append((px, py))
    middle = (segments[0][0] + segments[-1][2])/2

    def penalty(p):
        x, y = p
        # Include adjacent bends in the search for a clear 34×22 count badge.
        others = occupied[int(x//40)]
        overlap = sum(max(0, 38-abs(x-u)) * max(0, 26-abs(y-v)) for u, v in others)
        # Avoid the centre of an X crossing even for the first label placed.
        near = 0
        for a, b, c, d in index.get(int(x//40), []):
            if a <= x <= c and (a, b, c, d) not in segments:
                t = (x-a)/(c-a)
                near += max(0, 14-abs(y-(b+(d-b)*t)))
        return overlap, near, abs(x-middle)

    pos = min(candidates, key=penalty)
    key = int(pos[0]//40)
    for k in (key-1, key, key+1):
        occupied[k].append(pos)
    return " ".join(parts), list(pos)


def layout(paths: list[list[str]], box_w: float = 192, box_h: float = 86,
           gap_x: float = 84, gap_y: float = 36) -> dict:
    """Return node box origins, SVG centre lines and edge badge centres in pixels."""
    if not all(isfinite(x) and x > 0 for x in (box_w, box_h)):
        raise ValueError("Node width and height must be positive.")
    if not all(isfinite(x) and x >= 0 for x in (gap_x, gap_y)):
        raise ValueError("Node spacing cannot be negative.")
    # A badge and the final 6px arrow tip need enough horizontal breathing room.
    gap_x, gap_y = max(48.0, gap_x), max(10.0, gap_y)
    ids = list(dict.fromkeys(v for path in paths for v in path))
    if not ids:
        return dict(width=64.0, height=52.0, nodes={}, edges=[])
    number = {name: i for i, name in enumerate(ids)}
    edges = list(dict.fromkeys((number[a], number[b]) for path in paths for a, b in zip(path, path[1:])))
    ranks, returns = _rank(len(ids), edges)
    left, right = defaultdict(list), defaultdict(list)
    routes, order = {}, {}
    for a, b in edges:
        if (a, b) in returns:
            continue
        route = [a]
        for rank in range(ranks[a]+1, ranks[b]):
            route.append(len(ranks))
            ranks.append(rank)
        route.append(b)
        routes[a, b] = route
        order.update(dict.fromkeys(route))
        for v, w in zip(route, route[1:]):
            right[v].append(w)
            left[w].append(v)
    order.update(dict.fromkeys(range(len(ids))))
    cols = [[] for _ in range(max(ranks)+1)]
    for v in order:
        cols[ranks[v]].append(v)
    cols = _order(cols, left, right)
    band, ys = _centers(cols, len(ids), box_h, gap_y, left, right)
    # Alternate return lanes above/below the graph, away from forward labels.
    top = 26 + 34*((len(returns)+1)//2)
    # Very dense many-to-many transitions need more than one badge column.
    # Expand only the affected gutter, not the whole diagram.
    column_x = [32.0]
    for col, following in zip(cols, cols[1:]):
        degree = 2 * sum(len(right[v]) for v in col) / (len(col) + len(following))
        column_x.append(column_x[-1] + box_w + max(gap_x, 38*degree+6))
    xs = [column_x[rank] for rank in ranks]
    ys = {v: y+top for v, y in ys.items()}
    nodes = {name: [xs[i], ys[i]-box_h/2] for i, name in enumerate(ids)}
    start, end = _ports(right, ys, box_h), _ports(left, ys, box_h)
    pieces, index, occupied = {}, defaultdict(list), defaultdict(list)
    for edge, chain in routes.items():
        parts = []
        for v, w in zip(chain, chain[1:]):
            part = (xs[v]+box_w, start[v, w], xs[w]-(6 if w < len(ids) else 0), end[w, v])
            for k in range(int(part[0]//40), int(part[2]//40)+1):
                index[k].append(part)
            parts.append(part)
        pieces[edge] = parts
    # Short, nearly horizontal edges have less room to move a count label.
    def flexibility(edge):
        segs = pieces[edge]
        return len(segs), sum(abs(seg[1]-seg[3]) for seg in segs)

    forward = {edge: _curve(pieces[edge], index, occupied)
               for edge in sorted(pieces, key=flexibility)}
    lines, loop = [], 0
    for a, b in edges:
        if (a, b) in returns:
            side = 1 if loop % 2 else -1
            lane = top+band+26+34*(loop//2) if side > 0 else top-26-34*(loop//2)
            x, u = xs[a]+box_w, xs[b]-6
            dy = side*box_h*.37
            d = _return_path(x, ys[a]+dy, u, ys[b]+dy, lane, side, min(18, gap_x*.22))
            label = [(x+u)/2, lane]
            loop += 1
        else:
            d, label = forward[a, b]
        lines.append(dict(source=ids[a], target=ids[b], d=d, label=label))
    return dict(width=max(xs)+box_w+32, height=band+52+34*len(returns),
                nodes=nodes, edges=lines)
