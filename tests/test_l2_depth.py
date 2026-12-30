"""Tests for whole-pool but judgment-preserving log-depth instructions."""

import unittest

import numpy as np
import torch

from l2_depth import bandwidth, decide, depth, errors, losses, smooth, targets


class TestDepth(unittest.TestCase):
    def test_exclude_whole_slate_and_ties(self):
        z = np.array([[3., 1., 3., 3., 2.], [0., 1., 0., 2., 1.]])
        n = np.array([2, 3])
        expected = np.log([2., 4., 2.5, 1., 1.5])
        np.testing.assert_allclose(depth(z, n), expected)
        np.testing.assert_allclose(depth(5 * z + 9, n), expected)
        with self.assertRaises(ValueError):
            depth(z, n + 1)

    def test_temperature(self):
        n = np.array([200, 200])
        z = np.stack([np.arange(400), np.ones(400)])
        np.testing.assert_allclose(bandwidth(z, n), [12.5, 1.e-4])
        with self.assertRaises(ValueError):
            bandwidth(z[:, :200], n // 2)

    def test_shuffle_within_query_and_grade(self):
        y = np.tile(np.repeat([0, 1], 5), 2)
        student = np.arange(20) / 2.
        teacher = student + np.arange(20)
        n = np.array([10, 10])
        t, ids = targets(student, teacher, y, n)
        self.assertFalse(np.array_equal(ids, np.arange(20)))
        np.testing.assert_array_equal(ids // 5, np.arange(20) // 5)
        np.testing.assert_array_equal(t['Sham'], ids)
        np.testing.assert_array_equal(t['Grade'], np.repeat([2., 7., 12., 17.], 5))
        np.testing.assert_allclose(errors(teacher, student, n), [4.5, 14.5])
        with self.assertRaises(ValueError):
            targets(student, teacher, y[:5], n)

    def test_gradient_and_absolute_slate_position(self):
        z = torch.tensor([1., 2., 2.5, 3.], dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(lambda x: smooth(x, 1, 3, .5), (z,)))
        labels = torch.tensor([0, 3])
        ref = smooth(z, 1, 3, .5)
        target = torch.full_like(ref, -.1, requires_grad=True)

        def penalty(x):
            return losses(x, 1, 3, labels, .5, ref, target)

        h, d = penalty(z)
        h2, d2 = penalty(z + torch.tensor([0., 2., 2., 0.]))
        torch.testing.assert_close(h, h2)
        self.assertGreater(d2.item(), d.item())
        torch.testing.assert_close(d, penalty(z - 5)[1])
        d.backward()
        self.assertIsNone(target.grad)
        self.assertTrue((z.grad[1:3] < 0).all())
        self.assertTrue((z.grad[[0, 3]] > 0).all())
        self.assertAlmostEqual(z.grad.sum().item(), 0.)
        with self.assertRaises(ValueError):
            smooth(z, 0, 4, .5)

    def test_gates(self):
        k = ('zero', 'Weight', 'Human', 'Grade', 'Sham', 'Depth', 'WeMM')
        trial = np.ones(9) * .5
        table = {x: (trial, trial, trial, trial) for x in k}
        table['Depth'] = (trial + .01, trial + .01, trial, trial - .01)
        fit = {x: dict(error=float(table[x][-1].mean())) for x in k}
        work = {x: dict(count=100, mean=50, p95=80) for x in k}
        self.assertTrue(decide(table, fit, work, {'Depth': 0})['advance'])
        self.assertFalse(decide(table, fit, work, {'Depth': 1})['advance'])
        table['Sham'] = table['Depth']
        self.assertFalse(decide(table, fit, work, {'Depth': 0})['advance'])
        table.pop('Grade')
        with self.assertRaises(ValueError):
            decide(table, fit, work, {'Depth': 0})
