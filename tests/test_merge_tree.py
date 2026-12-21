"""Offline tree edits and the paths actually used to publish the final TSM."""
from copy import deepcopy

import pytest

from agents.merge_tree import Index
from core.tree import move_boundary
from tools.exporter import _index
from tools.flow_data import paths_at, segments, transitions


def mode(mid, *spans, children=(), uncertain=False):
    parts = [dict(video_id=v, start=a, end=b, evidence=[a, (a+b)/2], reason=mid,
                  uncertain=uncertain) for v, a, b in spans]
    return dict(id=mid, name=mid, description=mid, segments=parts, stages=list(children))


def stage(*modes):
    sid = 'S_' + modes[0]['id']
    return dict(id=sid, name=sid, goal=sid, modes=list(modes))


def tree(durations, *stages):
    task = dict(id='T1', name='Task', description='Process', video_ids=list(durations),
                stages=list(stages))
    return Index(task, durations)


def edit(kind, src, dst):
    return dict(kind=kind, source=src, target=dst, name='Continuous process', description='Same change')


def exported(index, expected):
    """Compare the exporter and flow graph with explicit per-video ground truth."""
    videos = [dict(id=v, name=v) for v in index.task['video_ids']]
    nodes, rows, *_ = _index(dict(tasks=[index.task], videos=videos), clips=True)
    pieces = segments(nodes, rows)
    paths = paths_at(pieces, len(videos), max(p['depth'] for p in pieces))
    assert set(index.leaves) == set(expected)
    for video, path in zip(videos, paths):
        v = video['id']
        actual = [pieces[i] for i in path]
        assert [(p['code'], p['start'], p['end']) for p in actual] == expected[v]
        assert [p['code'] for p in actual] == index.leaves[v]
        assert [p['start'] for p in actual] + [index.durations[v]] == [0] + [p['end'] for p in actual]
        assert all(p['clip'] for p in actual)
    return transitions(pieces, paths)


def test_parallel_retains_both_subtrees_and_unexpanded_members_then_aligns_leaves():
    initial = tree({'a': 4, 'b': 6, 'c': 3}, stage(
        mode('P', ('a', 0, 4), ('c', 0, 3), children=[
            stage(mode('L1', ('a', 0, 1))), stage(mode('L2', ('a', 1, 4)))]),
        mode('Q', ('b', 0, 6), children=[
            stage(mode('R1', ('b', 0, 2))), stage(mode('R2', ('b', 2, 6)))])))
    before = deepcopy(initial.task)
    with pytest.raises(ValueError):
        initial.validate(edit('parallel', 'L1', 'R1'))  # Still on separate branches.
    merged = initial.apply([edit('parallel', 'Q', 'P')])
    assert initial.task == before
    assert merged.modes['P']['name'] == 'Continuous process' and 'Q' not in merged.modes
    assert merged.chains['R2'] == ['P', 'R2']
    exported(merged, {'a': [('L1', 0, 1), ('L2', 1, 4)],
                      'b': [('R1', 0, 2), ('R2', 2, 6)], 'c': [('P', 0, 3)]})
    aligned = merged.apply([edit('parallel', 'R1', 'L1'), edit('parallel', 'L2', 'R2')])
    graph, routes = exported(aligned, {'a': [('L1', 0, 1), ('R2', 1, 4)],
                                       'b': [('L1', 0, 2), ('R2', 2, 6)], 'c': [('P', 0, 3)]})
    assert routes[0] == routes[1] and routes[0] != routes[2]
    assert graph['nodes'][routes[0][1]]['members'] == [0, 1]
    assert graph['nodes'][routes[2][1]]['members'] == [2]
    with pytest.raises(ValueError, match='order'):
        merged.apply([edit('parallel', 'R1', 'L2'), edit('parallel', 'R2', 'L1')])
    assert merged.leaves['b'] == ['R1', 'R2']


@pytest.mark.parametrize('src,dst', [('M1', 'M2'), ('M2', 'M1')])
def test_serial_preserves_each_clock_evidence_uncertainty_and_reason_order(src, dst):
    original = tree({'a': 5, 'b': 8},
                    stage(mode('M1', ('a', 0, 2), ('b', 0, 6), uncertain=True)),
                    stage(mode('M2', ('a', 2, 5), ('b', 6, 8))))
    result = original.apply([edit('serial', src, dst)])
    assert set(result.modes) == {dst}
    assert result.stage[dst]['goal'] == 'Same change'
    assert result.parts[dst]['a']['evidence'] == [0, 1, 2, 3.5]
    assert result.parts[dst]['b']['evidence'] == [0, 3, 6, 7]
    assert all(p['reason'] == 'M1 → M2' and p['uncertain'] for p in result.parts[dst].values())
    exported(result, {'a': [(dst, 0, 5)], 'b': [(dst, 0, 8)]})


def test_absorb_only_real_neighbours_per_video_and_keep_other_members():
    initial = tree({'a': 7, 'b': 5, 'c': 4},
                   stage(mode('W', ('a', 0, 1), ('b', 0, 2), uncertain=True)),
                   stage(mode('X', ('b', 2, 3))),
                   stage(mode('Y', ('a', 1, 7), ('b', 3, 5), ('c', 0, 4))))
    assert initial.pair('W', 'Y')['videos'] == ['a']
    with pytest.raises(ValueError):
        initial.apply([edit('serial', 'W', 'Y')])
    first = initial.apply([edit('absorb', 'W', 'Y')])
    assert first.parts['W'] == {'b': initial.parts['W']['b']}
    assert first.parts['Y']['b'] == initial.parts['Y']['b']
    assert first.parts['Y']['c'] == initial.parts['Y']['c']
    assert first.parts['Y']['a']['uncertain'] and first.modes['Y']['name'] == 'Y'
    exported(first, {'a': [('Y', 0, 7)], 'b': [('W', 0, 2), ('X', 2, 3), ('Y', 3, 5)],
                     'c': [('Y', 0, 4)]})
    both = initial.apply([edit('absorb', 'W', 'Y'), edit('absorb', 'W', 'X')])
    assert 'W' not in both.modes
    exported(both, {'a': [('Y', 0, 7)], 'b': [('X', 0, 3), ('Y', 3, 5)], 'c': [('Y', 0, 4)]})


def test_serial_can_join_a_whole_variant_without_relabelling_other_routes():
    original = tree({'a': 4, 'b': 3}, stage(mode('A', ('a', 0, 2), ('b', 0, 1))),
                    stage(mode('B', ('a', 2, 4)), mode('C', ('b', 1, 3))))
    with pytest.raises(ValueError):
        original.apply([edit('serial', 'B', 'A')])
    result = original.apply([edit('serial', 'A', 'B')])
    assert result.modes['A']['name'] == 'A' and result.modes['B']['name'] == 'Continuous process'
    exported(result, {'a': [('B', 0, 4)], 'b': [('A', 0, 1), ('C', 1, 3)]})


def test_absorb_across_depths_updates_both_ancestor_edges_and_remains_editable():
    initial = tree({'a': 10, 'b': 8},
                   stage(mode('P', ('a', 0, 4), ('b', 0, 3), children=[
                       stage(mode('A', ('a', 0, 2))), stage(mode('W', ('a', 2, 4)))])),
                   stage(mode('Q', ('a', 4, 10), ('b', 3, 8), children=[
                       stage(mode('R', ('a', 4, 8), children=[
                           stage(mode('B', ('a', 4, 6))), stage(mode('C', ('a', 6, 8)))])),
                       stage(mode('D', ('a', 8, 10)))])))
    with pytest.raises(ValueError):
        initial.apply([edit('absorb', 'W', 'C')])
    result = initial.apply([edit('absorb', 'W', 'B')])
    assert set(result.modes) == {'P', 'Q', 'R', 'B', 'C', 'D'}
    assert result.parts['P']['a']['reason'] == 'A'
    assert result.parts['P']['a']['evidence'] == [0, 1]
    for mid in ('B', 'R', 'Q'):
        assert result.parts[mid]['a']['start'] == 2
        assert result.parts[mid]['a']['evidence'][:2] == [2, 3]
    expected = {'a': [('P', 0, 2), ('B', 2, 6), ('C', 6, 8), ('D', 8, 10)],
                'b': [('P', 0, 3), ('Q', 3, 8)]}
    exported(result, expected)
    move_boundary([result.task], 'a', 'S_P', 2.5)
    expected['a'][:2] = [('P', 0, 2.5), ('B', 2.5, 6)]
    exported(Index(result.task, result.durations), expected)


def test_normalization_folds_only_the_affected_video_back_to_parent():
    original = tree({'a': 4, 'b': 5}, stage(mode('P', ('a', 0, 4), ('b', 0, 5), children=[
        stage(mode('W', ('a', 0, 1), ('b', 0, 2))),
        stage(mode('X', ('a', 1, 4)), mode('Y', ('b', 2, 5)))])))
    result = original.apply([edit('absorb', 'W', 'X')])
    assert result.parts['P']['a']['reason'] == 'W → X'
    assert set(result.parts['W']) == {'b'} and 'X' not in result.parts
    exported(result, {'a': [('P', 0, 4)], 'b': [('W', 0, 2), ('Y', 2, 5)]})


def test_trimmed_source_parent_uses_surviving_evidence_only():
    initial = tree({'a': 5}, stage(mode('P', ('a', 0, 4), children=[
        stage(mode('A', ('a', 0, 1))), stage(mode('B', ('a', 1, 2))), stage(mode('W', ('a', 2, 4)))])),
        stage(mode('Q', ('a', 4, 5))))
    initial.parts['P']['a'].update(evidence=[3], reason='A → B → W')
    result = initial.apply([edit('absorb', 'W', 'Q')])
    assert result.parts['P']['a']['reason'] == 'A → B'
    assert result.parts['P']['a']['evidence'] == [0, .5, 1, 1.5]


@pytest.mark.parametrize('edits', [
    [edit('absorb', 'A', 'C')],
    [edit('absorb', 'A', 'missing')],
    [edit('parallel', 'A', 'B')],
    [edit('serial', 'P', 'Q')],
    [edit('absorb', 'A', 'B'), edit('absorb', 'C', 'B')],
    [edit('parallel', 'P', 'Q'), edit('serial', 'A', 'B')],
])
def test_illegal_or_overlapping_batch_is_atomic(edits):
    original = tree({'a': 4, 'b': 5}, stage(
        mode('P', ('a', 0, 4), children=[stage(mode('A', ('a', 0, 1))),
            stage(mode('B', ('a', 1, 3))), stage(mode('C', ('a', 3, 4)))]),
        mode('Q', ('b', 0, 5))))
    before = deepcopy(original.task)
    with pytest.raises(ValueError):
        original.apply(edits)
    assert original.task == before


@pytest.mark.parametrize('bad', [
    dict(start=0.9), dict(start=1.1), dict(end=1), dict(end=2.9),
    dict(end=3.1), dict(end=float('nan')), dict(video_id='foreign'),
    dict(evidence=[0.99]), dict(evidence=[3]), dict(evidence=[float('inf')]),
])
def test_reject_invalid_members_times_and_evidence(bad):
    last = mode('B', ('a', 1, 3))
    last['segments'][0].update(bad)
    with pytest.raises(ValueError):
        tree({'a': 3}, stage(mode('A', ('a', 0, 1))), stage(last))


def test_reject_duplicate_members_and_invalid_child_coverage():
    with pytest.raises(ValueError):
        tree({'a': 3}, stage(mode('A', ('a', 0, 1)), mode('B', ('a', 1, 3))))
    with pytest.raises(ValueError):
        tree({'a': 3}, stage(mode('P', ('a', 0, 3), children=[
            stage(mode('A', ('a', 0, 1))), stage(mode('B', ('a', 1, 2)))])))
