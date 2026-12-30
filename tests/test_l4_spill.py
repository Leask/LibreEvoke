"""Silencing is diagnostic. Both request frames must be protected."""

import numpy as np

from l4_spill import permitted


def test_require_both_lower_and_upper_bounds_across_frames():
    first = np.array([[1., 2., 0., 1.]])
    second = np.array([[0., 1., 2., 0.]])
    limit = np.array([[1., 1., np.inf, 1.]])
    goal = np.array([[1., 1., 1., 0.]])
    targets = [(limit, goal), (limit, goal)]
    np.testing.assert_equal(permitted([first, second], targets), [False, False, False, True])
