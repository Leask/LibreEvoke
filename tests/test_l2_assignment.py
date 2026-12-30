"""Brute force the list bound and test the training derivative separately."""

from itertools import permutations
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from l2_assignment import ARMS, exposure, hinge, objective, signals, summarize
from l2_metrics import GAIN, one


class TestAssignment(unittest.TestCase):
    def test_all_permutations(self):
        y = np.array([3, 2, 3, 0, 1])
        g = GAIN[y]
        d = 1. / np.log2(2 + np.arange(5))
        all_p = np.array(list(permutations(d)))
        best = (all_p @ g).max()
        face = all_p[np.isclose(all_p @ g, best, rtol=0., atol=1.e-12)]
        for z in [np.zeros(5), g, np.array([.1, 2., -.25, 2., 1.])]:
            loss, grad = hinge(z, g, d)
            expected = ((all_p @ (z - g)).max() - (face @ (z - g)).max()) / best
            self.assertAlmostEqual(loss, expected)
            self.assertGreaterEqual(loss + 1.e-12, 1 - one(z, y)[0])
            self.assertAlmostEqual(grad.sum(), 0.)

    def test_derivative(self):
        g = np.array([.01, .1, 1., .1])
        z = np.array([.3, 1.2, .4, .15])
        d = 1. / np.log2(2 + np.arange(4))
        _, grad = hinge(z, g, d)
        for i, e in enumerate(np.eye(4) * 1.e-6):
            h = (hinge(z + e, g, d)[0] - hinge(z - e, g, d)[0]) / 2.e-6
            self.assertAlmostEqual(h, grad[i])

    def test_norm_and_invariance(self):
        y = np.array([1, 0, 3, 3, 2])
        z = torch.tensor([.3, 1., .25, .1, -.1], requires_grad=True)
        hi, lo = np.nonzero(y[:, None] > y)
        base = torch.autograd.grad(F.softplus(z[lo] - z[hi]).mean(), z)[0]
        for arm in ARMS:
            value, row = objective(z, y, arm)
            g = torch.autograd.grad(value, z)[0]
            torch.testing.assert_close(g.norm(), base.norm())
            self.assertTrue(summarize([row] * 199)['eligible'])
        g, _ = signals(GAIN[y] * 5, y)
        np.testing.assert_array_equal(g, 0.)
        with self.assertRaises(ValueError):
            signals(np.zeros(5), np.zeros(5, int))

    def test_cut_and_ties(self):
        z = np.arange(12, 0, -1, dtype=float)
        z[9:] = 0.
        d = np.r_[np.ones(10), 0., 0.]
        np.testing.assert_allclose(exposure(z, d)[9:], [1 / 3] * 3)
        y = np.array([3] * 10 + [1, 0])
        z[9] = 3.
        g, _ = signals(z, y)
        np.testing.assert_array_equal(g, 0.)
