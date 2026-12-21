"""Geometry checks for the shared trajectory diagram. No rendering or network."""

from itertools import combinations

import pytest

from tools.flow_layout import layout


def _line_points(d):
    values = iter(d.split())

    def point():
        return float(next(values)), float(next(values))

    for command in values:
        assert command in {"M", "L", "C"}
        if command == "M":
            a = point()
            yield a
            continue
        if command == "C":
            b, c, end = point(), point(), point()
        else:
            b, end = a, point()
            c = end
        for j in range(1, 41):
            t = j/40
            z = 1-t
            yield tuple(z**3*p+3*z*z*t*q+3*z*t*t*r+t**3*s for p, q, r, s in zip(a, b, c, end))
        a = end


def _check(paths, w=192, h=86, gx=84, gy=36):
    graph = layout([list(p) for p in paths], w, h, gx, gy)
    nodes = graph["nodes"]
    edges = graph["edges"]
    assert graph == layout([list(p) for p in paths], w, h, gx, gy)
    assert set(nodes) == {v for p in paths for v in p}
    assert [(e["source"], e["target"]) for e in edges] == list(
        dict.fromkeys((a, b) for p in paths for a, b in zip(p, p[1:])))
    for x, y in nodes.values():
        assert 0 <= x <= graph["width"]-w and 0 <= y <= graph["height"]-h
    for (x, y), (u, v) in combinations(nodes.values(), 2):
        assert abs(x-u) >= w+gx-.001 or abs(y-v) >= h+gy-.001
    for e in edges:
        points = list(_line_points(e["d"]))
        start, end = nodes[e["source"]], nodes[e["target"]]
        assert points[0][0] == pytest.approx(start[0]+w, abs=.001)
        assert points[-1][0] == pytest.approx(end[0]-6, abs=.001)
        assert start[1] <= points[0][1] <= start[1]+h
        assert end[1] <= points[-1][1] <= end[1]+h
        for x, y in points:
            assert 0 <= x <= graph["width"] and 0 <= y <= graph["height"]
            for u, v in nodes.values():
                assert not (u+.001 < x < u+w-.001 and v < y < v+h)
        x, y = e["label"]
        assert 17 <= x <= graph["width"]-17 and 11 <= y <= graph["height"]-11
        for u, v in nodes.values():
            assert not (u-17 < x < u+w+17 and v-11 < y < v+h+11)
    for a, b in combinations(edges, 2):
        x, y = a["label"]
        u, v = b["label"]
        assert abs(x-u) >= 34 or abs(y-v) >= 22
    return nodes


def test_split_join_uses_aligned_rows_and_centered_endpoints():
    nodes = _check(["SABCF", "SDEGF", "SABCF"])
    x, y = 0, 1
    assert nodes["S"][y] == nodes["F"][y] == (nodes["A"][y]+nodes["D"][y])/2
    assert nodes["A"][y] == nodes["B"][y] == nodes["C"][y]
    assert nodes["D"][y] == nodes["E"][y] == nodes["G"][y]
    assert nodes["A"][x] == nodes["D"][x]
    assert nodes["B"][x] == nodes["E"][x]
    assert nodes["C"][x] == nodes["G"][x]


def test_optional_step_does_not_bend_parallel_branches():
    nodes = _check(["SABCFGHMZ", "SABCEFGHMZ", "S01234MZ"], 188, 94, 84, 38)
    for branch in ("ABCEFGH", "01234", "SMZ"):
        assert len({nodes[v][1] for v in branch}) == 1


def test_dense_crossing_badges():
    _check(["S"+a+b+"Z" for a in "ABCD" for b in "abcd"])


@pytest.mark.parametrize("paths", [
    ["SABCDZ", "SEBZ", "SFGHZ", "SBIHZ", "SZ"],  # edges skip multiple columns
    ["SACF", "SBDF", "SADF", "SBCF"],           # an unavoidable crossing
    ["SAAABABCDF", "SADCBAF"],                    # self, reciprocal and back edges
    ["SAZ", "SBCZ", "SDZ", "SEFGZ", "SZ"],     # variable depths
    ["XX"], ["X"], ["", "A", "BC"], [],
])
def test_routes_do_not_enter_other_nodes(paths):
    _check(paths)


def test_non_default_dimensions_and_arbitrary_ids():
    paths = [["Start", "M-5", "__dummy_0", "End"], ["Start", "M-5", "End"]]
    _check(paths, w=132.5, h=58, gx=92, gy=20)
    with pytest.raises(ValueError):
        layout(paths, box_h=float("nan"))
