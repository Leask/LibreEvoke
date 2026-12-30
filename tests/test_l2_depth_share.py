"""Conservation and degenerate cases for L2.35 attribution."""

import unittest

import numpy as np

from l2_depth_share import allocate


class TestShare(unittest.TestCase):
    def test_disjoint_modes_and_reversal(self):
        x = np.array([1., 1., 1., -2., 1.])
        n = np.array([2, 3])
        y = np.zeros_like(x)
        mean, relative = allocate(x, y, n)
        np.testing.assert_allclose(mean, [1., 0.])
        np.testing.assert_allclose(relative, [0., 4. / 3])
        np.testing.assert_allclose(allocate(y, x, n), (-mean, -relative))
        with self.assertRaises(ValueError):
            allocate(x, y, n + 1)

    def test_mixed_cancellation(self):
        x = np.array([2., -1.])
        y = np.array([5., 1.])
        a, b = allocate(x, y, np.array([2]))
        self.assertAlmostEqual(a.item() + b.item(), -1.5)
