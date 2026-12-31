"""Exact rank and protection decisions on tied scores."""

import numpy as np

from l4_kp_eval import measure
from l4_swap import effects, legal


def test_all_changes_match_resort_with_ties_and_cutoffs():
    s = np.repeat(np.arange(40, 0, -1), 3).astype(float)
    p = np.array([0, 4, 9, 10, 99, 100, 119])
    n = np.array([2, 3, 8, 11, 101, 118])
    row = dict(positive=p, negative=n)
    d = np.repeat(np.arange(len(s)), 4)
    z = np.tile([0., s[9], s[99], 41.], len(s))
    g, r, exits, losses = effects(row, s, d, z)
    alt = np.tile(s, (len(d), 1))
    alt[np.arange(len(d)), d] = z
    diff = measure(alt, [row]*len(d)) - measure(s[None], [row])
    np.testing.assert_allclose(diff[:, :2], np.column_stack((g, r)), atol=1e-14)
    before = np.argsort(-s, kind='stable').argsort()[p]
    after = np.argsort(-alt, kind='stable').argsort()[:, p]
    np.testing.assert_array_equal(exits, ((before < 100) & (after >= 100)).sum(1))
    won = s[p, None] > s[n]
    broken = alt[:, p, None] <= alt[:, None, n]
    np.testing.assert_array_equal(losses, (won & broken).sum((1, 2)))


def test_swap_cannot_add_zero_retained_or_dropped_key():
    c = np.array([[2, 5, 0, -4, -8]], np.int8)
    slots = np.array([[4, 0, 1]])
    assert np.nonzero(legal(c, slots))[2].tolist() == [3, 3, 3]
