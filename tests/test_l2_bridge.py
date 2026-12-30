"""The missing axis is identifiable without labeling an outsider negative."""

import unittest

import numpy as np
import torch

from l2_bridge import anchors, assess, margins, objective, targets, ARMS


class BridgeTest(unittest.TestCase):
    def test_missing_coordinate(self):
        own = torch.tensor([2., 3., 4.], dtype=torch.double, requires_grad=True)
        extra = torch.arange(16, dtype=torch.double, requires_grad=True)
        grades = torch.tensor([2, 2, 1])
        target = torch.arange(16, dtype=torch.double).flip(0)
        link = target.mean() - 7.
        before = objective(own, extra, grades, target, None)
        self.assertEqual(before.item(), objective(own, extra + 1., grades, target, None).item())
        corrected = objective(own, extra, grades, target, link)
        gap = extra - own[:2].mean() - (target - 7.)
        human = torch.nn.functional.softplus(own[2] - own[:2]).mean()
        self.assertAlmostEqual(corrected.item(), (human + .5 * gap.square().mean()).item())
        self.assertAlmostEqual(corrected.item(), objective(own + 1., extra + 1., grades, target, link).item())
        self.assertAlmostEqual(torch.autograd.grad(corrected - before, extra)[0].sum().item(), 4.5)

    def test_best_not_always_e(self):
        m = anchors(np.array([1, 2, 2, 3, 0]), np.array([3, 2]))
        b = margins(np.arange(5), np.ones((2, 16)), m)
        np.testing.assert_array_equal(b, [-.5, -2.])
        with self.assertRaises(ValueError):
            anchors(np.array([0]), np.array([2]))

    def test_preserve_histogram(self):
        z, t = np.arange(12.), np.arange(12.) ** 2
        out, order = targets(z, t)
        self.assertFalse(np.any(order == z))
        np.testing.assert_array_equal(np.sort(out['Shuffle'] - z), np.sort(t - z))
        np.testing.assert_allclose(out['Global'] - z, (t - z).mean())
        with self.assertRaises(ValueError):
            targets(t, t)

    def test_no_promotion_by_constant(self):
        y = np.tile([2, 1], 10)
        n = np.full(10, 2)
        goal = np.arange(10.)
        d = {a: (y, np.zeros((10, 16))) for a in ('zero', *ARMS)}
        d['Link'] = y, np.full((10, 16), 5.)
        self.assertFalse(assess(d, y, n, goal)['advance'])
        d['Link'] = y, np.repeat(goal[:, None], 16, axis=1)
        self.assertTrue(assess(d, y, n, goal)['advance'])
