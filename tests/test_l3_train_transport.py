"""Counterexamples to summing independently feasible wins."""

from unittest import TestCase

import numpy as np

from l3_train_transport import FLOOR, TARGET, curve


class Feasibility(TestCase):
    def test_each_separately_but_not_both(self):
        p = np.array([.5, .5])
        diff = np.eye(2)
        result = curve(p, diff, np.array([-.6, -.6]), 2)
        self.assertAlmostEqual(result[1], .1 + TARGET)
        self.assertTrue(np.isinf(result[2]))

    def test_preserve_positive_or_tied_sibling(self):
        p = np.array([.5, .5])
        for bias in (-.5, -.45):
            result = curve(p, np.eye(2), np.array([-.6, bias]), 1)
            self.assertTrue(np.isinf(result[1]))

    def test_reuse_one_transfer_for_two_wins(self):
        p = np.array([.5, .5])
        result = curve(p, np.array([[1., 0.], [1., 0.]]), np.array([-.6, -.7]), 2)
        np.testing.assert_allclose(result, [0., .1 + TARGET, .2 + TARGET])

    def test_tight_support_and_zero_action(self):
        p = np.array([.5, .5])
        result = curve(p, np.eye(2), np.array([-1. + TARGET + FLOOR / 4, -2.]), 1)
        self.assertTrue(np.isinf(result[1]))
        np.testing.assert_array_equal(curve(p, np.eye(2), np.zeros(2), 2), [0.])
        with self.assertRaises(ValueError):
            curve(2 * p, np.eye(2), np.zeros(2), 1)
