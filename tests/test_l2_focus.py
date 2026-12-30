import unittest

import numpy as np

from l2_focus import ARMS, sample, substitutions


class Rivals(unittest.TestCase):
    def test_selection(self):
        y = np.array([3, 2, 0, 1, 2, 3])
        arms, _ = sample(y, np.random.default_rng(7))
        self.assertEqual(arms['Near'][0].size, 4)
        self.assertEqual(arms['Random'][0].size, 4)
        self.assertTrue((y[arms['Near'][1]] == 2).all())
        for i, j in arms.values():
            self.assertTrue((y[i] > y[j]).all())

    def test_no_exact_kept(self):
        v, flag = sample(np.array([0, 1, 2]), np.random.default_rng(7))
        self.assertFalse(flag)
        for name in ARMS:
            self.assertEqual(len(v[name][0]), 3)

    def test_ties(self):
        v, stats = substitutions(np.array([1., 1., 1.]), np.arange(3.),
                                 np.array([3, 2, 0]), np.array([3]))
        self.assertEqual(len(v), 1)
        self.assertEqual(stats['fixed'], .5)
        self.assertEqual(stats['broken'], 0.)
