import unittest

import numpy as np
import torch

from l2_rotation import evaluate_one, objective, unit


class Rotation(unittest.TestCase):
    def test_orthogonal(self):
        z = torch.tensor([.2, .5, 1., 2., 5.], dtype=torch.double, requires_grad=True)
        y = torch.tensor([1, 1, 2, 2, 2])
        t = unit(torch.tensor([1., 2., 3., 1., 2.], dtype=torch.double), y)[0]
        loss, silent = objective(z, t, y)
        self.assertFalse(silent)
        loss.backward()
        for level in y.unique():
            self.assertAlmostEqual(z.grad[y == level].sum().item(), 0.)
        self.assertAlmostEqual(z.grad.dot(z).item(), 0.)
        self.assertAlmostEqual(objective(4 * z + 3 * y, t, y)[0].item(), loss.item())
        self.assertAlmostEqual(objective(z, -t, y)[0].item(), -loss.item())

    def test_constant(self):
        z = torch.ones(5, dtype=torch.double, requires_grad=True)
        loss, silent = objective(z, torch.arange(5).double(), torch.tensor([1, 1, 2, 2, 2]))
        self.assertTrue(silent)
        loss.backward()
        self.assertEqual(loss.item(), 0.)
        self.assertTrue(torch.equal(z.grad, torch.zeros_like(z)))

    def test_pairs(self):
        z = np.array([1., 1., 3., 2.])
        y = np.array([0, 0, 1, 1])
        x = np.arange(4.)
        acc, _, a, b, n = evaluate_one(z, x, x, y)
        self.assertEqual((acc, a, b, n), (.25, 0, .75, 2))
        self.assertEqual(evaluate_one(z, x, y, y)[0], .5)
