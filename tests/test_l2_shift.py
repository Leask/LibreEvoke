"""Common offsets must vanish before bounding, without changing the initial Jacobian."""

import unittest

import torch

from l2_posting_features import DIM
from l2_shift import center, fit, inspect


class ShiftTest(unittest.TestCase):
    def test_offset(self):
        w = torch.tensor([[1., 2., 0.]], dtype=torch.double)
        g = torch.tensor([[1., 4., 9.]], dtype=torch.double)
        torch.testing.assert_close(center(g, w), center(g + 90., w))
        self.assertEqual(center(g, w)[0, -1], 0.)
        self.assertAlmostEqual((w * center(g, w)).sum().item(), 0.)

    def test_initial_derivative(self):
        w = torch.tensor([[1., 2., 0.]], dtype=torch.double)
        g = torch.zeros_like(w, requires_grad=True)
        y = []
        for raw in (g, center(g, w)):
            out = w * torch.exp(.69 * torch.tanh(raw))
            y.append(torch.autograd.grad(out[0, 0] / out.sum(), g)[0])
        torch.testing.assert_close(y[0], y[1])

    def test_fit(self):
        torch.set_num_threads(1)
        w = torch.ones(16, 3)
        z = torch.zeros(16, 3, 772 + DIM)
        z[:, 0, 772] = 1.
        z[:, 1, 772] = -1.
        x = torch.cat([z, w[:, :, None]], dim=2)
        goal = w.clone()
        goal[:, 0] = 2.
        model, trace = fit(dict(x=x, base=w), goal)
        self.assertLess(trace[-1], trace[0])
        self.assertEqual(inspect(model, x, w.numpy())['used']['same'], 0.)
