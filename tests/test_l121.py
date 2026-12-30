"""Disjoint matching, prefix invariants, budget accounting and hard replay."""

from itertools import combinations, product
from pathlib import Path
import sys

import pytest

np = pytest.importorskip('numpy')
pytest.importorskip('torch')
pytest.importorskip('scipy')
pytest.importorskip('safetensors')
pytest.importorskip('pyarrow')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from l121_complement import contrasts
from l121_diagnose import inventory, slices
from l121_depth import DEPTHS, budget, matching, pick, policy, reveal
from l121_score import GATES, decision, joint, strata
from l121_stop import certify
from l121_supply import choose, supply
from l121_within import slope


def test_skip_best_if_it_blocks_two_independent_pairs():
    assert matching([(0, 1), (0, 2), (1, 3)]) == (1, 2)
    assert matching([(0, 1), (1, 2), (2, 3), (0, 3)]) == (0, 2)
    assert matching([(1, 1)]) == ()


def test_matching_against_exhaustive_search():
    rng = np.random.default_rng(121)
    for _ in range(90):
        edges = [tuple(v) for v in rng.integers(11, size=(12, 2))]
        expected = next(ix for k in range(4, -1, -1)
                        for ix in combinations(range(len(edges)), k)
                        if len({u for i in ix for u in edges[i]}) == 2 * k)
        assert matching(edges) == expected


def test_selection_ignores_truth_and_discards_shared_family_and_tie():
    ids = np.array([[1, 2], [3, 4], [5, 6], [0, 2], [7, 6]])
    fam = np.array([0, 0, 1, 2, 3, 4, 4, 5])
    g = np.array([1., 1., 1., 2., 2.])
    d = np.array([2., -2., -3., 2., -3.])
    row = np.zeros(5, int)

    def run(pair, gap, delta):
        return pick(np.ones(2, bool), row, pair, fam, abs(delta) - abs(gap))[0]

    chosen = run(ids, g, d)
    assert np.array_equal(chosen, run(ids[:, ::-1], -g, -d))
    assert chosen[0].tolist() == [0, 1, 4, -1]
    y = reveal(chosen, g, d)
    assert y.tolist() == [[-1, 1, 1, 0], [0, 0, 0, 0]]
    assert np.array_equal(y, -reveal(chosen, -g, -d))


def test_empty_t_and_empty_budget():
    q = np.ones(4, bool)
    rows = np.zeros(0, int)
    chosen, displaced = pick(q, rows, np.empty((0, 2), int), rows, rows)
    assert (chosen == -1).all() and not displaced.any()
    alloc, price = budget(np.arange(4), np.arange(4), 1)
    assert not alloc.any() and price == 0


def test_balanced_round_and_equal_cost():
    depth = np.array([4, 4, 2, 2, 1, 1, 1, 1])
    linked = np.array([0, 1, 2, 3, 0, 0, 0, 0])
    picks, price = budget(depth, linked, 10)
    assert price == 8
    assert np.all(picks.sum(2) * np.array(DEPTHS) == price)
    few, _ = budget(np.full(10, 4), np.arange(10) % 3, 8)
    assert len(np.unique((np.arange(10) % 3)[few[0, 1]])) == 3


def test_exact_subset_and_fair_label_expectations():
    y = np.array(list(product([-1, 1], repeat=4)))
    depth = np.full(len(y), 4)
    picks, price = budget(depth, np.arange(len(y)), 4)
    arms = policy(dict(y=y, depth=depth, picks=picks, price=price))
    for k in (1, 2):
        orders = list(combinations(range(4), k))
        exact = np.mean([y[:, ix].sum(1) > 0 for ix in orders], axis=0)
        assert np.allclose(arms[f'random{k}'], exact)
    for k in (2, 4):
        for i, first in enumerate(y[:, 0]):
            exact = np.mean([first + sum(p) > 0 for p in product([-1, 1], repeat=k - 1)])
            assert arms[f'fair{k}'][i] == exact
    assert not arms['all4'][y.sum(1) == 0].any()


def test_joint_probabilities_keep_inactive_baseline():
    hits = np.array([[1, 0, 1], [0, 1, 0], [1, 0, 1], [0, 1, 0]], bool)
    row = np.array([0, 1, 2, 1])
    active = np.array([True, True, False])
    p = np.array([.25, .5, 0.])
    assert np.allclose(joint(row, hits, active, p), [.125, .5])


def test_null_matches_first_label_and_exposure():
    data = dict(depth=np.array([4, 4, 2, 4]), mass=np.ones(4), active=np.ones(4, bool),
                y=np.array([[1], [1], [-1], [1]]))
    row = np.array([0, 1, 2, 3, 3])
    code = strata(row, data, 2)
    assert code[0] == code[1] and len(set(code)) == 3


def test_advance_requires_signal_beyond_fair_extra_labels():
    arm = 'all2'
    item = dict(component=dict(ci=[.01, .02]), linked=dict(ci=[.01, .02]),
                pooled=.01, outside=.01)
    comps = {arm + ':' + k: item for k in ('original', *GATES[arm])}
    data = dict(comparisons=comps, seeds=[dict(all2=.7, first2=.6)] * 8)
    assert decision(data, data, arm)['advance']
    comps['all2:fair2'] = dict(item, pooled=-.01)
    assert not decision(data, data, arm)['advance']


def test_conflicts_keep_order_and_distinguish_unavailable():
    d = dict(y=np.array([[1, -1, 0, 0], [-1, 1, 0, 0], [1, 0, 0, 0], [-1, -1, -1, -1]]),
             depth=np.array([2, 2, 1, 4]), picks=np.zeros((2, 3, 4), bool))
    take = slices(d)
    assert np.flatnonzero(take['first_only']).tolist() == [0]
    assert np.flatnonzero(take['second_only']).tolist() == [1]
    assert np.flatnonzero(take['unanimous']).tolist() == [3]
    assert take['n2_1'].sum() == 2


def test_repeated_comparisons_are_not_new_supervision():
    f = dict(group=np.array([0, 1]), links=np.array([1, 1]))
    keys = np.array([[0, 1, 2], [1, 1, 2]])
    out = inventory([keys, keys], f)
    assert out == dict(labels=4, distinct=2, queries=2, groups=2, linked=1, top=2)


def test_expanded_supply_has_cross_pool_pairs_but_no_a1_or_b():
    from l117_steps import BLOCKS

    seed = 12100
    pairs = np.array(list(combinations(range(8), 2)))
    for k, held in enumerate(BLOCKS):
        other = sorted(set(range(8)) - set(held))
        order = np.random.default_rng(seed * 100 + k).permutation(other)
        chosen = pairs[supply(np.arange(8), pairs, seed, k)]
        assert len(chosen) == 6
        assert set(chosen.ravel()) == set(order[2:])
        assert np.isin(chosen, order[2:4]).sum(1).tolist().count(1) == 4


def test_open_eligibility_does_not_depend_on_a2_signs_or_activate_absent():
    f = dict(group=np.arange(2), links=np.arange(2))
    db = dict(family=np.arange(4), pairs=np.array([[0, 0, 1], [1, 2, 3]]))
    data = dict(row=np.arange(2), gap=np.array([0., 0.]), x=np.array([[1., 0.], [0., 1.]]))
    prior = dict(active=np.array([True, False]), mass=np.ones(2), up=np.zeros(2, int),
                 down=np.ones(2, int), ix=np.array([], int))
    d = choose(f, db, data, prior, np.arange(2), 1)
    assert d['depth'].tolist() == [1, 0]
    assert not policy(d)['all1'].any()


def test_prefix_certificate_is_earliest_exact_stop_for_all_vote_sequences():
    votes = np.array(list(product([-1, 1], repeat=4)))
    cost, decisions = certify(votes)
    assert np.array_equal(decisions, votes.sum(1) > 0)
    for y, n in zip(votes, cost):
        for k in (n - 1, n):
            matches = votes[(votes[:, :k] == y[:k]).all(axis=1)]
            assert len(set(matches.sum(1) > 0)) == (1 if k == n else 2)
    empty, _ = certify(votes[:0])
    assert len(empty) == 0


def test_within_query_slope_removes_mix_and_respects_counts():
    q = np.repeat(np.arange(3), 2)
    x = np.array([0., .5, .5, 1., 0., .5])
    n = np.array([10, 20, 10, 10, 10, 10])
    baseline = np.array([.6, .1, .8])[q]
    for effect in (0., .2):
        result = slope(x, (baseline + effect * x) * n, n, q[:, None], q, 2)
        assert result['beta'] == pytest.approx(effect)
        assert result['outside'] == pytest.approx(effect)
        assert result['groups'] == 3


def test_complement_can_produce_negative_slope_even_under_random_labels():
    # With four of five comparisons in T, B is the exact remainder.
    b = np.arange(5)
    t = np.array([b[b != i] for i in b])
    labels = np.array([1, 1, 0, 0, 0])
    xy, xx = contrasts(t, b, labels, np.random.default_rng(1), 30)[2]
    assert np.allclose(xy / xx, -4.)
