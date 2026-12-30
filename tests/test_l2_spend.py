"""Constraint Jacobian, shared variance, and hard caps."""

import itertools
import unittest

import numpy as np
from scipy import sparse
import torch

from l2_spend import ARMS, D, Q, features, inclusion, moments, problem, select, train


class SpendTest(unittest.TestCase):
    def test_budget(self):
        a = torch.tensor([[1., -.5, .4, .7]], dtype=torch.double, requires_grad=True)
        w = torch.tensor([[1., 4., 2., 0.]], dtype=torch.double)
        r = inclusion(a, w, Q)
        self.assertAlmostEqual((r * w).sum().item(), Q * 7, places=7)
        self.assertEqual(r[0, -1], 0.)
        self.assertTrue(torch.autograd.gradcheck(lambda v: inclusion(v, w, Q), (a,), eps=1.e-4, atol=1.e-5))

    def test_variance(self):
        r, p, t, u, v = .4, .7, .9, 3., 4.
        z = torch.tensor([r, p, t, u, v], dtype=torch.double)
        mean, variance = moments(*z)
        values = []
        for a, b, c in itertools.product(range(2), repeat=3):
            prob = (r if a else 1 - r) * (p if b else 1 - p) * (t if c else 1 - t)
            values.append((prob, a * (b * u - c * v)))
        self.assertAlmostEqual(sum(w * x for w, x in values), mean.item())
        self.assertAlmostEqual(sum(w * (x - mean.item()) ** 2 for w, x in values), variance.item())
        self.assertAlmostEqual(moments(*z, split=True)[1].item() - variance.item(),
                               2 * r * (1 - r) * p * u * t * v)

    def test_sort_and_skip(self):
        q = sparse.csr_matrix([[2., 2., 1.]])
        d = sparse.csr_matrix([[2., 3., 4.], [5., 0., 0.], [6., 1., 0.]])
        df, x = features(q, d)
        v = select(q, df, x, [0, 0], Q)
        np.testing.assert_array_equal(v.toarray(), [[2., 0., 1.]])
        u = select(d, df, x, [0, 0], D)
        np.testing.assert_array_equal(u.toarray(), [[0., 3., 4.], [5., 0., 0.], [6., 0., 0.]])

    def test_matched_gap(self):
        q = sparse.csr_matrix([[2., 0.]])
        d = sparse.csr_matrix([[1., 0.], [1., 0.]])
        fn, n = problem(q, d, np.array([1, 0]), np.array([2]), np.array([-1., 0.]), 1., 'cpu')
        self.assertEqual(n, 1)
        zero = torch.zeros((2, 2), dtype=torch.double)
        self.assertAlmostEqual(fn(zero, 'Copy').item(), Q * 8 * D * (1. - D), places=7)
        self.assertAlmostEqual(fn(zero, 'Joint').item() - fn(zero, 'Copy').item(), 1., places=7)
        self.assertGreater(fn(zero, 'Split').item(), fn(zero, 'Joint').item())

    def test_missing_and_training(self):
        torch.set_num_threads(1)
        q = sparse.csr_matrix([[1., 2., 3.], [0., 1., 2.]])
        d = sparse.csr_matrix([[2., 0., 1.], [2., 1., 0.], [0., 4., 0.], [2., 2., 1.]])
        args = q, d, np.array([2, 1, 2, 0]), np.array([2, 2]), np.zeros(4)
        fn, n = problem(*args, 2., 'cpu')
        self.assertEqual(n, 2)
        for arm in ARMS:
            theta = torch.zeros((2, 2), dtype=torch.double, requires_grad=True)
            val = fn(theta, arm)
            val.backward()
            self.assertTrue(torch.isfinite(theta.grad).all())
        fit = train(fn, 'Joint', 'cpu')
        self.assertEqual(len(fit['trace']), 33)
        self.assertLess(fit['trace'][-1], fit['trace'][0])
