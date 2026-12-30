"""Isotonic KKT, brute-force oracle and list loss invariances."""

import itertools
import unittest

import numpy as np

from l2_order import error, project, targets, SEED


class TestOrder(unittest.TestCase):
    def test_exhaustive(self):
        rng = np.random.default_rng(SEED)
        for _ in range(10):
            t = rng.normal(size=6)
            y = np.array([0, 3, 2, 2, 3, 1])
            a = t[np.lexsort((t, y))]
            best = np.inf
            for bits in itertools.product([0, 1], repeat=len(t) - 1):
                parts = np.split(a, np.flatnonzero(bits) + 1)
                b = np.concatenate([np.full(len(p), p.mean()) for p in parts])
                if min(np.diff(b)) >= 0:
                    best = min(best, np.square(a - b).sum())
            values, _ = targets(t, y, rng)
            self.assertAlmostEqual(np.square(t - values['Order']).sum(), best)
            for k in np.unique(y):
                ix = y == k
                np.testing.assert_array_equal(sorted(values['Order'][ix]), sorted(values['Permute'][ix]))
                np.testing.assert_allclose(values['Order'][ix].mean(), values['Grade'][ix])

    def test_loss(self):
        a = np.arange(4.)
        b = np.array([3., 1., 4., 2.])
        z = a - b
        gaps = np.triu(np.square(z[:, None] - z[None, :]))
        self.assertAlmostEqual(error([a + 7], [b]), gaps.sum() / 32)
        with self.assertRaises(ValueError):
            project(a, np.ones(4))
