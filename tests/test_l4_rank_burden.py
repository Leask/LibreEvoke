from itertools import product

import numpy as np

from l4_rank_burden import best_curve, bootstrap, decompose, frontier


def test_decomposition_distinguishes_displacing_grade_from_new_competition():
    row = dict(positive=[0], negative=[1])
    ranked = np.arange(101)
    drop = ranked.copy()
    drop[[0, 100]] = [100, 0]
    result = decompose(drop, ranked, row)
    assert np.allclose(result[:2], [-1., -1.])
    assert np.allclose(result[:2], result[2:4] + result[4:6])
    assert result[-1] == -1
    flip = ranked.copy()
    flip[[0, 1]] = [1, 0]
    assert np.allclose(decompose(flip, ranked, row)[4:6], 0)
    unjudged = np.array([1, 2, 0])
    good = np.array([0, 2, 1])
    assert np.allclose(decompose(unjudged, good, row)[2:4], 0)


def test_repeated_groups_do_not_turn_into_equal_group_weight():
    rows = [dict(group=k) for k in ['a', 'b', 'b']]
    effects = np.ones((3, 7))
    effects[0] = 0
    result = bootstrap(rows, effects)
    assert result['n10'] == [2 / 3, 0, 1]


def test_frontier_matches_full_joint_label_search():
    a, b = np.arange(6), np.arange(6)[::-1]
    pairs = [(a, b), (b, a), (a, a)]
    for dcg in [False, True]:
        curves = [best_curve(x, y, [0], [1, 2, 4], 3, dcg, 9) for x, y in pairs]
        brute = np.full(10, -np.inf)
        for labels in product([0, 1], repeat=9):
            total = 0.
            for i, (x, y) in enumerate(pairs):
                bits = labels[3 * i:3 * i + 3]
                p = np.array([1, *bits[:2], 0, bits[2], 0])
                diff = (p[x.argsort()] - p[y.argsort()])[:3]
                weights = 1 / np.log2(np.arange(3) + 2)
                total += (weights @ diff / weights[:p.sum()].sum() if dcg
                          else diff.sum() / p.sum())
            brute[sum(labels)] = max(brute[sum(labels)], total / 3)
        assert np.allclose(frontier(curves, 9), brute)
        assert np.allclose(frontier(curves, 2), brute[:3])
