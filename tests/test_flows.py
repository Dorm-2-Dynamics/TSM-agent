"""Trajectory and playback indices, without rendering figures or calling a model."""

from tools.flow_data import paths_at, segments, transitions


def test_level_cuts_keep_short_branches_and_unexpanded_repetitions():
    nodes = [dict(id=f"n{i}", name=f"Node {i}", desc="Action") for i in range(14)]
    first = [0, 1, 2]
    alternate = [0, 1, 3]
    finish = [0, 4, 5]
    child = first + [6, 7]
    other = first + [8, 9]
    # Storage order differs from replay order. Only the first occurrence of
    # node 2 has children, and the other recording follows a shallower branch.
    intervals = [
        (0, finish, 4, 5), (0, first, 0, 3), (0, first, 3, 4),
        (0, child, 0, 1), (0, other, 1, 3),
        (0, other + [10, 11], 1, 2), (0, other + [12, 13], 2, 3),
        (1, finish, 2, 3), (1, alternate, 0, 2),
    ]
    items = segments(nodes, [
        dict(chain=chain, video=vid, start=a, end=b, clip=f"{i}.mp4", uncertain=False)
        for i, (vid, chain, a, b) in enumerate(intervals)
    ])
    assert paths_at(items, 2, 1) == [[1, 2, 0], [8, 7]]
    assert paths_at(items, 2, 2) == [[3, 4, 2, 0], [8, 7]]
    paths = paths_at(items, 2, 3)
    assert paths == [[3, 5, 6, 2, 0], [8, 7]] == paths_at(items, 2, 4)
    for vid, path in enumerate(paths):
        assert all(items[i]["video"] == vid for i in path)
        assert all(items[i]["end"] == items[j]["start"] for i, j in zip(path, path[1:]))
    level, routes = transitions(items, paths)
    assert routes == [
        ["start", "n7", "n11", "n13", "n2", "n5", "end"],
        ["start", "n3", "n5", "end"],
    ]
    assert level["nodes"]["n5"] == dict(members=[0, 1], segments=[0, 7])
    assert [items[i]["clip"] for i in level["nodes"]["n5"]["segments"]] == ["0.mp4", "7.mp4"]


def test_transitions_count_videos_but_preserve_every_replay_pair():
    items = [dict(key=k) for k in "AABABABA"]
    paths = [[0, 1, 2, 3, 4], [5, 6], [], [7]]
    level, routes = transitions(items, paths)
    assert len(routes) == 3
    assert level["paths"] == paths
    assert level["nodes"]["A"] == dict(members=[0, 1, 3], segments=[0, 1, 3, 5, 7])
    edges = {(e["source"], e["target"]): e for e in level["edges"]}
    assert len(edges) == len(level["edges"]) == 6
    assert edges["A", "A"]["occurrences"] == [[0, 1]]
    assert edges["B", "A"]["occurrences"] == [[2, 3]]
    assert edges["A", "B"]["members"] == [0, 1]
    assert edges["A", "B"]["occurrences"] == [[1, 2], [3, 4], [5, 6]]
    assert edges["A", "B"]["segments"] == [2, 4, 6]
    assert edges["start", "A"]["occurrences"] == [[None, 0], [None, 5], [None, 7]]
    assert edges["B", "end"]["occurrences"] == [[4, None], [6, None]]
    assert edges["B", "end"]["segments"] == [4, 6]
    assert edges["A", "end"]["members"] == [3]
