"""Ranking attribution swaps scores, not document identities or qrels."""

import numpy as np

from l4_prior_spill import partition, shapley


def test_unknown_is_not_an_opponent_and_safety_is_query_local():
    rows = [dict(positive=[0, 1], negative=[2]),
            dict(positive=[2], negative=[0, 1])]
    parts = partition(rows, np.array([True, False, False, True]))
    assert parts.tolist() == [[0, 1, 2, 3], [2, 2, 1, 3]]


def test_exact_four_way_interaction_is_shared_equally():
    vals = [np.array([1. * (i == 15), float(i & 1)]) for i in range(16)]
    assert np.array_equal(shapley(vals), [[.25] * 4, [1., 0., 0., 0.]])
