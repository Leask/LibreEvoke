"""Interaction algebra, score path and all-arm promotion checks."""

import unittest

import numpy as np
import torch

from l2_tokenflux_fit import ARMS, assess, center, cosine, objective, pieces


class TokenFitTest(unittest.TestCase):
    def test_grid_invariance(self):
        x = torch.arange(12, dtype=torch.float32).reshape(3, 4).square()
        prior = torch.tensor([[9., -3., 1., 10.]])
        salience = torch.tensor([[2.], [-5.], [3.]])
        torch.testing.assert_close(center(x + prior + salience), center(x), atol=1.e-5, rtol=0.)
        self.assertAlmostEqual(cosine(x, x.flip(0)).item(), -1., places=5)
        self.assertEqual(cosine(x, torch.zeros_like(x)).item(), 0.)

    def test_sparse_evidence_matches_dense_gather(self):
        logits = torch.tensor([[1., 5., 0.], [3., 2., 4.], [-3., -2., -1.]], requires_grad=True)
        ids = logits.topk(2, dim=1).indices
        gate = torch.tensor([1., 2., .5])
        docs = torch.tensor([[2., 1., 0.], [3., 0., 4.]])
        slots = torch.tensor([1, 2])
        z = pieces(logits, ids, gate, slots, docs, 2.)
        torch.testing.assert_close(z, torch.tensor([[3., 8.5], [0., 0.]]))
        z.sum().backward()
        self.assertEqual(logits.grad[0].abs().sum(), 0.)
        self.assertEqual(logits.grad[1, 1], 0.)
        self.assertGreater(logits.grad[1, 2], 0.)

    def test_swap_preserves_human(self):
        z = torch.tensor([2., 1., 0.])
        y = torch.tensor([3, 2, 1])
        x = torch.tensor([[0., 1., 2.], [2., 1., 0.]])
        args = (z, z, y, z, x, x, torch.tensor([1, 0]))
        h = objective('Human', *args)
        torch.testing.assert_close(objective('Span', *args), h)
        torch.testing.assert_close(objective('Swap', *args), h + 1.)
        torch.testing.assert_close(objective('Random', *args), h + 1.)
        for arm in ARMS:
            torch.testing.assert_close(objective(arm, z, z, y, z, None, None, None), h)

    def test_learning_is_not_promotion(self):
        table = {k: np.zeros((3, 6)) for k in ('zero', 'Weight', *ARMS)}
        fit = {k: float(k == 'Span') for k in ('Weight', *ARMS)}
        work = {k: dict(count=1, mean=2., p95=3.) for k in table}
        empty = dict.fromkeys(table, 0)
        self.assertFalse(assess(table, fit, work, empty)['advance'])
        table['Span'][1] = .003
        self.assertTrue(assess(table, fit, work, empty)['advance'])
        fit['Random'] = 1.
        self.assertFalse(assess(table, fit, work, empty)['advance'])
