"""Counterfactuals must never count an unsafe top three as a retained set."""

import numpy as np

from l4_ladder_contrast import estimate, first, grouped


def test_depth_adds_alternatives_not_a_fourth_posting():
    gain = np.array([[1., 1., 0., 0., 0., 0.],
                     [0., 0., 1., 1., 0., 0.],
                     [0., 1., 0., 0., 0., 0.]])
    active = np.ones(6, bool)
    gap = np.array([1., 2.])
    limit = np.array([np.inf, np.inf, 0.])
    assert first(np.arange(6), gain, [0, 1], gap, limit, active) == 6
    assert first(np.array([3, 2, 0, 1, 4, 5]), gain, [0, 1], gap, limit, active) == 3


def test_empty_claims_and_undefined_resamples_remain_visible():
    sizes = grouped(np.ones(3), np.array([0, 2, 2]), 4)
    assert sizes.tolist() == [1., 0., 2., 0.]
    assert estimate(np.array([.5, 1., np.nan, 1.])) == [.5, 1., 1., 1]
