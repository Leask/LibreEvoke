"""Hard-support replay, conditional loss and matched placebo checks."""

import unittest

import numpy as np
import torch
from torch.nn import functional as F

from l2_cut import ARMS, corrections, objective, permute, plan, summarize


class TestCut(unittest.TestCase):
    def setUp(self):
        self.keys = np.arange(16)[::-1]
        self.grades = torch.tensor([1, 0, 2])
        self.offset = torch.tensor([1., 1., -2.], dtype=torch.double)
        self.x = torch.arange(80, 0, -1, dtype=torch.double)[None].requires_grad_()
        self.d = torch.zeros(3, 80, dtype=torch.double)
        self.d[2, 64] = .5
        self.d[1, 65] = .25
        self.d[1, 61] = .75
        self.d.requires_grad_()

    def compute(self, arm):
        q, loss, stat = objective(self.x, self.d, 3., self.offset, self.grades, self.keys, arm)
        dq, dd = torch.autograd.grad(loss, (self.x, self.d))
        return q, loss, stat, dq, dd

    def test_logit_changes(self):
        q, loss, stat, _, _ = self.compute(ARMS[0])
        hi, lo = torch.where(self.grades[:, None] > self.grades)
        z = (q @ self.d.T).flatten() / 3 + self.offset
        delta, coeff = corrections(self.x[0], torch.arange(80), self.d, 3., z, hi, lo)
        self.assertFalse(coeff.requires_grad)
        for j in range(16):
            swapped = q.detach().clone()
            swapped[0, 63 - j] = 0
            swapped[0, 64 + j] = self.x[0, 64 + j]
            v = (swapped @ self.d.T).flatten() / 3 + self.offset
            expected = F.softplus(v[lo] - v[hi]).mean() - loss
            torch.testing.assert_close(expected, delta[j])
        self.assertEqual(stat[:4], [16, 2, 1, 3])

    def test_chain(self):
        q, loss, _, main, d = self.compute('C')
        grads = []
        for arm in ARMS:
            hard, value, _, g, doc = self.compute(arm)
            for a, b in [(hard, q), (loss, value), (d, doc)]:
                self.assertTrue(torch.equal(a, b))
            grads.append(g - main)
        self.assertLess(grads[0][0, 64], 0)
        self.assertGreater(grads[0][0, 65], 0)
        self.assertFalse(torch.equal(*grads))
        for g in grads:
            torch.testing.assert_close(g[0, 64:], -g[0, 48:64].flip(0))
        torch.testing.assert_close(grads[0].norm(), grads[1].norm())
        self.assertEqual(int(main[0, 64:].count_nonzero()), 0)

    def test_padding_and_ties(self):
        with torch.no_grad():
            self.x[:, :66] = 1.
            self.x[:, 66:] = 0.
        q, _, stat, g, _ = self.compute('Shuffled')
        self.assertEqual(stat[0], 2)
        self.assertEqual(int(q[0, :64].sum()), 64)
        self.assertTrue(torch.isfinite(g).all())
        self.assertEqual(int(g[0, 66:].count_nonzero()), 0)
        with torch.no_grad():
            self.x[:, 64:] = 0.
        _, _, stat, empty, _ = self.compute('Exchange')
        self.assertEqual(stat[0], 0)
        self.assertTrue(torch.equal(empty, self.compute('C')[3]))
        self.assertFalse(summarize([stat] * 199)['eligible'])

    def test_control(self):
        self.assertEqual(permute(torch.arange(7), self.keys).tolist(), [3, 2, 1, 0, 6, 5, 4])
        np.testing.assert_array_equal(plan(), plan())
        self.assertEqual(plan().shape, (199, 16))
        self.grades.zero_()
        with self.assertRaises(ValueError):
            self.compute('Exchange')
        with self.assertRaises(ValueError):
            summarize([])
