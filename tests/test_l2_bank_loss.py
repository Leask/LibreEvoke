"""Verify score-gradient and zero-replay controls."""

import unittest

import numpy as np
import torch

from l2_bank import shuffle_indices
from l2_bank_loss import penalty, targets


class TestResidual(unittest.TestCase):
    def test_gradient(self):
        t = np.random.default_rng(1).normal(size=(199, 16))
        x = np.random.default_rng(2).normal(size=(199, 16))
        values, report = targets(t, x, shuffle_indices(199))
        self.assertEqual(report['changed'], 199)
        zero = torch.from_numpy(x[0])
        z = zero.clone().requires_grad_()
        losses = {}
        for arm, corrections in values.items():
            target = torch.from_numpy(corrections[0])
            loss = penalty(z, zero, target)
            losses[arm] = loss.item()
            grad, = torch.autograd.grad(loss, z)
            torch.testing.assert_close(grad, -target / 16.)
            torch.testing.assert_close(loss, penalty(z + 4., zero, target))
        self.assertEqual(losses['Anchor'], 0.)
        self.assertAlmostEqual(losses['Real'], losses['Permuted'])
        with self.assertRaises(ValueError):
            targets(t, t, shuffle_indices(199))

    def test_full_pair_identity(self):
        rng = np.random.default_rng(3)
        t, z, x = torch.from_numpy(rng.normal(size=(3, 16)))
        h = t - x
        actual = penalty(z, x, h - h.mean())
        diff = z - t
        torch.testing.assert_close(actual, .25 * (diff[:, None] - diff).square().mean())


if __name__ == '__main__':
    unittest.main()
