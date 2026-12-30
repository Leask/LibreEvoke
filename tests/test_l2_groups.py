"""Strict-pair partition and gradient identities."""

import unittest

import numpy as np
import torch

from l2_groups import ARMS, build, compare, coverage, events, objective


class GroupTest(unittest.TestCase):
    def test_all_strict_once(self):
        y = np.array([3, 1, 3, 0, 1, 2, 0])
        actual, sham, counts = build(y, [(0, 0, 7)])
        seen = np.zeros((7, 7))
        for p, n in actual[0]:
            seen[np.ix_(p, n)] += 1.
        np.testing.assert_array_equal(seen, y[:, None] > y)
        self.assertEqual(counts[2], seen.sum())
        self.assertEqual([(len(p), len(n)) for p, n in actual[0]],
                         [(len(p), len(n)) for p, n in sham[0]])
        self.assertEqual(events(np.zeros(4)), [])
        with self.assertRaises(ValueError):
            build(y, [(0, 0, 1)])

    def test_gradient(self):
        z = torch.tensor([1., 2., 4., 0.], dtype=torch.double, requires_grad=True)
        pairs = events(np.array([3, 3, 2, 2]))
        loss = objective(z, pairs, 'Group')
        gap = z[2:, None] - z[:2]
        expected = torch.log1p(torch.exp(gap).sum())
        torch.testing.assert_close(loss, expected)
        loss.backward()
        mass = 1. - torch.exp(-loss)
        torch.testing.assert_close(z.grad[:2], -mass * torch.softmax(-z[:2], 0))
        torch.testing.assert_close(z.grad[2:], mass * torch.softmax(z[2:], 0))
        torch.testing.assert_close(objective(z, pairs, 'Single'), torch.log1p(torch.exp(gap).sum(0)).mean())
        torch.testing.assert_close(objective(z, pairs, 'Edge'), torch.log1p(torch.exp(gap)).mean())
        self.assertTrue(torch.isfinite(objective(z * 500., pairs, 'Group')).item())

    def test_no_tied_comparisons(self):
        z = torch.tensor([1., 2., 3.])
        e = events(np.array([1, 0, 0]))
        for name in ('Group', 'Single', 'Sham'):
            torch.testing.assert_close(objective(z + 42., e, name), objective(z, e, 'Single'))
        vals = coverage(np.array([2., 1., 1., 0., 0.]), np.array([2, 2, 1, 3, 3]), np.array([3, 2]))
        self.assertEqual(vals[0], .5)
        self.assertTrue(np.isnan(vals[1]))

    def test_gate(self):
        rows = {k: (np.zeros(4),) * 4 for k in ('zero', *ARMS)}
        work = {k: dict(mean=100, p95=100, count=100) for k in rows}
        rows['Group'] = (np.array([.003] * 4),) * 4
        self.assertTrue(compare(rows, work)['advance'])
        work['Group']['p95'] = 103
        self.assertFalse(compare(rows, work)['advance'])
        with self.assertRaises(ValueError):
            compare(rows, {})
