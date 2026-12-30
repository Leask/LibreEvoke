"""Label-independent selection and fixed-denominator exposure."""

import unittest

import numpy as np

from l2_frontier import grade, union


class PoolTests(unittest.TestCase):
    def test_tied_cut(self):
        x = np.r_[np.ones(13), 0., 0.]
        y = np.r_[np.arange(14), 0.]
        ids, common = union(x, y)
        np.testing.assert_array_equal(ids, np.arange(14))
        self.assertEqual(common, 11)

    def test_ideal_outside(self):
        d = np.array([0., -2.])
        self.assertAlmostEqual(grade(d, np.array([True, False]), 2), 1. / (1. + 1. / np.log2(3)))
        self.assertEqual(grade(d, np.array([False, False]), 2), 0.)

    def test_negative_logits_are_scores(self):
        y = np.array([True, False])
        self.assertAlmostEqual(grade(-np.ones(2), y, 1), (1. + 1. / np.log2(3)) / 2.)
