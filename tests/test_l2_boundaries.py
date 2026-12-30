"""Prefix identities are independent of insertion order."""

import unittest

import numpy as np

from l2_boundaries import account, boundaries, audit, D
from l2_metrics import one


class TestBoundaries(unittest.TestCase):
    def test_short_and_ties(self):
        for n in (1, 5, 10, 12):
            x = np.arange(n) // 3
            y = np.arange(n) % 4
            b = boundaries(x, y, [n])
            self.assertAlmostEqual(b.sum(), one(x, y)[0])
            np.testing.assert_allclose(b, boundaries(x[::-1], y[::-1], [n]))

    def test_last_only(self):
        y = np.array([0] * 9 + [3, 0])
        x = -np.arange(11)
        out = boundaries(x, y, [11]) - boundaries(x, y[::-1] * 0, [11])
        self.assertAlmostEqual(out[0, -1], D[-1])
        self.assertEqual(out[0, :-1].sum(), 0.)

    def test_mixed(self):
        y = np.ones((2, 10))
        x = y.copy()
        x[1] = -1.
        out = account(y, x, {'all': slice(None)})['all']
        self.assertEqual((out['positive'], out['damage'], out['shared'], out['net']), (5., 5., 5., 0.))
        with self.assertRaises(ValueError):
            audit({}, y, [1], 2, {})
