"""Pure, offline checks for the global projection and its evidence requirements."""
from copy import deepcopy
from itertools import combinations

import pytest

from agents.equivalence import Projection, comparisons, pair
from agents.merge_tree import Index


def mode(mid, video, start, end, *children):
    return dict(id=mid, name=mid, description=f'Original description for {mid}', stages=list(children),
                segments=[dict(video_id=video, start=start, end=end)])


def stage(*modes):
    return dict(id='S_' + modes[0]['id'], modes=list(modes))


def sequence(*ids):
    stages = [stage(mode(mid, 'V', i, i+1)) for i, mid in enumerate(ids)]
    return Projection(Index(dict(id='T', video_ids=['V'], stages=stages), {'V': len(ids)}))


def compare(projection, a, b, dynamics='same', progress='same'):
    projection.checked[pair(a, b)] = dict(dynamics=dynamics, progress=progress)


def commit(projection, decision='confirm'):
    dynamics, nodes = projection.propose()
    checks = {i: dict(decision=decision, name='Shared ' + ''.join(group), description='Evidence for the whole group')
              for i, group in enumerate(nodes) if len(group) > 1}
    projection.commit(dynamics, nodes, checks)
    return projection.mapping()


def test_overlapping_hypotheses_and_existing_classes_require_every_direct_check_once():
    proposed = [dict(ids=['B', 'A']), dict(ids=['C', 'B']), dict(ids=['E', 'D']),
                dict(ids=['A', 'B']), dict(ids=['F', 'G'])]
    # A previously reviewed class bridges two otherwise separate hypotheses.
    wanted = set(combinations('ABCDE', 2)) | {('F', 'G')}
    checked = {('C', 'D'): {}, ('A', 'B'): {}}
    pending = comparisons(proposed, [('C', 'D')], checked)
    assert set(pending) == wanted - checked.keys()
    assert len(pending) == len(set(pending))
    assert pending[:3] == [('B', 'C'), ('D', 'E'), ('F', 'G')]
    assert comparisons(proposed, [('C', 'D')], wanted) == []


@pytest.mark.parametrize('progress', ['different', 'uncertain'])
def test_same_dynamics_does_not_imply_same_progress(progress):
    projection = sequence('A', 'B')
    compare(projection, 'A', 'B', progress=progress)
    mapping = commit(projection)
    assert mapping['A']['dynamics_id'] == mapping['B']['dynamics_id']
    assert mapping['A']['node_id'] != mapping['B']['node_id']
    assert [mapping[m]['name'] for m in 'AB'] == ['A', 'B']
    assert 'share only the dynamics class' in projection.checked['A', 'B']['status']


def test_nonadjacent_occurrences_can_share_a_node_without_shortening_the_path():
    projection = sequence('A', 'B', 'C')
    compare(projection, 'C', 'A')
    mapping = commit(projection)
    route = projection.index.leaves['V']
    assert route == ['A', 'B', 'C']
    first, middle, last = [mapping[mid]['node_id'] for mid in route]
    assert first == last != middle
    assert [(projection.index.parts[mid]['V']['start'], projection.index.parts[mid]['V']['end'])
            for mid in route] == [(0, 1), (1, 2), (2, 3)]


@pytest.mark.parametrize('ac', [
    None, ('uncertain', 'same'), ('different', 'same'), ('same', 'different')
])
def test_nontransitive_triple_never_uses_an_indirect_approval(ac):
    projection = sequence('A', 'B', 'C')
    compare(projection, 'A', 'B')
    compare(projection, 'B', 'C')
    if ac:
        compare(projection, 'A', 'C', *ac)
    mapping = commit(projection)
    assert mapping['A']['node_id'] == mapping['B']['node_id'] != mapping['C']['node_id']
    assert (mapping['A']['dynamics_id'] == mapping['C']['dynamics_id']) == bool(ac and ac[0] == 'same')
    for group in projection.nodes:
        for key in combinations(group, 2):
            assert projection.checked[key]['progress'] == projection.checked[key]['dynamics'] == 'same'


def test_different_depth_is_allowed_but_ancestor_cannot_share_its_descendants_node():
    parent = mode('P', 'V1', 0, 2, stage(mode('A', 'V1', 0, 1)), stage(mode('B', 'V1', 1, 2)))
    task = dict(id='T', video_ids=['V1', 'V2'], stages=[stage(parent, mode('C', 'V2', 0, 3))])
    original = deepcopy(task)
    index = Index(task, {'V1': 2, 'V2': 3})
    assert ('A', 'C') not in index.pairs and ('C', 'A') not in index.pairs
    projection = Projection(index)
    compare(projection, 'P', 'A')
    compare(projection, 'A', 'C')
    compare(projection, 'P', 'C', progress='different')
    mapping = commit(projection)
    assert mapping['A']['node_id'] == mapping['C']['node_id'] != mapping['P']['node_id']
    assert mapping['B']['node_id'] not in {mapping['A']['node_id'], mapping['P']['node_id']}
    assert task == original and index.leaves == {'V1': ['A', 'B'], 'V2': ['C']}


def test_later_round_requires_new_member_against_the_whole_class_and_fresh_confirmation():
    projection = sequence('A', 'B', 'C')
    original = deepcopy(projection.index.task)
    compare(projection, 'A', 'B')
    first = commit(projection)
    assert first['A']['name'] == first['B']['name'] == 'Shared AB'
    assert first['C']['name'] == 'C'
    pending = comparisons([dict(ids=['B', 'C'])], projection.dynamics, projection.checked)
    assert pending == [('B', 'C'), ('A', 'C')]
    compare(projection, 'B', 'C')
    assert projection.propose()[1] == [('A', 'B'), ('C',)]
    compare(projection, 'A', 'C')
    dynamics, nodes = projection.propose()
    assert nodes == [('A', 'B', 'C')]
    with pytest.raises(ValueError, match='cover'):
        projection.commit(dynamics, nodes, {})
    assert projection.mapping() == first
    latest = commit(projection)
    assert {row['name'] for row in latest.values()} == {'Shared ABC'}
    assert len({row['node_id'] for row in latest.values()}) == 1
    assert projection.index.task == original


@pytest.mark.parametrize('decision', ['reject', 'uncertain', 'incompatible'])
def test_global_counterexample_revokes_previous_approval_without_affecting_another_class(decision):
    projection = sequence('A', 'B', 'C', 'D')
    compare(projection, 'A', 'B')
    compare(projection, 'C', 'D')
    before = commit(projection)
    assert before['A']['node_id'] == before['B']['node_id']
    dynamics, nodes = projection.propose()
    checks = {0: dict(decision=decision),
              1: dict(decision='confirm', name='Shared CD', description='Evidence for the whole group')}
    projection.commit(dynamics, nodes, checks)
    mapping = projection.mapping()
    assert mapping['A']['node_id'] != mapping['B']['node_id']
    assert [mapping[m]['name'] for m in 'AB'] == ['A', 'B']
    assert mapping['C'] == mapping['D'] and mapping['C']['name'] == 'Shared CD'
    assert (mapping['A']['dynamics_id'] != mapping['B']['dynamics_id']) == (decision == 'incompatible')
    assert projection.propose() == (projection.dynamics, projection.nodes)
    assert 'Global check' in projection.checked['A', 'B']['status']


def test_mechanism_conflict_keeps_other_progress_group_in_same_type_intact():
    projection = sequence('A', 'B', 'C', 'D')
    for a, b in combinations('ABCD', 2):
        compare(projection, a, b, progress='same' if a+b in ('AB','CD') else 'different')
    commit(projection)
    assert len(projection.dynamics) == 1
    projection.commit(projection.dynamics, projection.nodes, {
        0: dict(decision='incompatible'),
        1: dict(decision='confirm', name='CD', description='Evidence for the whole group'),
    })
    mapping = projection.mapping()
    assert mapping['C'] == mapping['D']
    assert len({item['dynamics_id'] for item in mapping.values()}) == 3
