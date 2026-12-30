"""Conditional controls must preserve joint overlap and costs."""

import unittest

import numpy as np
from scipy import sparse

from l2_lexjoint import exposure, joint, strata


class JointTests(unittest.TestCase):
    def test_same_pattern_and_singleton(self):
        lex = sparse.csc_matrix([[1., 2.], [2., 1.], [0., 4.], [0., 0.]])
        actual = np.array([True, False, True, True])
        new, live, movable, paid = joint(lex, actual, np.random.default_rng(2))
        self.assertEqual(new[:2].sum(), 1)
        self.assertTrue(new[2])
        self.assertFalse(new[3])
        self.assertEqual(movable, 2)
        self.assertEqual(paid, 3)
        np.testing.assert_array_equal(live, [0, 1, 2])

    def test_multiword_exact(self):
        x = np.zeros((4, 90))
        x[:, 0] = 1.
        x[1, 64] = 1.
        x[2, 89] = 1.
        _, groups = strata(sparse.csc_matrix(x))
        self.assertEqual(groups[0], groups[3])
        self.assertEqual(len(set(groups)), 3)

    def test_top_ties_and_no_match(self):
        self.assertAlmostEqual(exposure(np.ones(20), np.arange(20) < 5), 2.5)
        self.assertAlmostEqual(exposure(np.zeros(20), np.arange(20) < 5), 0.)
