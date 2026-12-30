"""Independent rank-by-group audit tests."""

import unittest

import numpy as np

from l2_frontier_review import tie_average


class FrontierReviewTests(unittest.TestCase):
    def test_ties_bridge_cut(self):
        x = np.r_[np.full(8, 1.), np.full(5, -2.)]
        gold = np.arange(13) == 12
        target = (1. / np.log2(10) + 1. / np.log2(11)) / 5.
        self.assertAlmostEqual(tie_average(x, gold, 1), target)
        self.assertAlmostEqual(tie_average(x[::-1], gold[::-1], 1), target)

    def test_missing_gold(self):
        x = np.array([-7., -5.])
        self.assertEqual(tie_average(x, np.array([False, False]), 2), 0.)
        self.assertAlmostEqual(tie_average(x, np.array([False, True]), 3),
                               1. / (1.5 + 1. / np.log2(3)))
