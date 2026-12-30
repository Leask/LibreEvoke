"""Known-position accounting identities."""

import unittest

import numpy as np

from l2_account_background import aggregate, partition


class TestDecomposition(unittest.TestCase):
    def test_displacement(self):
        p = np.array([0, 1])
        a, _ = partition(np.array([.2, .1, .8]), .4, p, [0])
        b, _ = partition(np.array([.2, .1, .1]), .4, p, [0])
        self.assertAlmostEqual(a[1], b[1])
        self.assertGreater(a[2], b[2])
        self.assertEqual(a[4], 1.)
        self.assertLess(a[5], 0.)
        self.assertEqual(b[5], 0.)
        diff, conflict, within = aggregate(np.array([a - b, a - b]), [0, 1])
        self.assertFalse(conflict or within)
        self.assertAlmostEqual(diff['all_ndcg']['mean'], a[5])

    def test_full_subset(self):
        x, r = partition(np.array([1., 2., 2.]), .1, [1, 2], [0, 1])
        self.assertEqual(r, 1.)
        self.assertEqual(x[5], 0.)
        self.assertEqual(x[2], 0.)
