"""Fractional boundary and conditional competitor count tests."""

import unittest

import numpy as np
from scipy import sparse
import torch

from l2_refresh import choose_cpu, competitors, conditional, fixed_pool, positive_mask


class TestFrontier(unittest.TestCase):
    def test_permuted_batch_replay(self):
        docs = sparse.csr_matrix(np.array([[4., 2.], [2., 0.], [0., 4.], [0., 4.]], 'f'))
        a = np.tile([0, 1], (2, 1))
        raw = dict(cols=a, base=np.ones((2, 2)), semantic=a == 0, gold=a[:, :1],
                   valid=a[:, :1] == 0, frontier=a, mask=a >= 0)
        fixed = fixed_pool(docs, raw, 'cpu')
        rows = np.array([1, 0])
        replay = choose_cpu(docs, raw, rows, np.tile([1., .5], (2, 1)).astype('f'))
        torch.testing.assert_close(fixed[rows], replay, rtol=0., atol=0.)
        torch.testing.assert_close(replay[:, 1:], torch.full((2, 3), 1. / 3.))

    def test_boundaries(self):
        scores = torch.tensor([[7., 5., 2., 2., 2.], [2., 1., 0., 0., 0.]])
        positive = positive_mask(scores, torch.tensor([[0, 0], [1, 2]]),
                                 torch.tensor([[True, False], [True, True]]))
        w = competitors(scores, positive, torch.tensor([2, 0]), 4)
        torch.testing.assert_close(w, torch.tensor([[0., 1., 1/3, 1/3, 1/3], [0., 0., 0., 0., 0.]]))
        torch.testing.assert_close(w.sum(1), torch.tensor([2., 0.]))

    def test_likelihood(self):
        scores = torch.tensor([[2., 1., 5., 5.]], requires_grad=True)
        positive = torch.tensor([[True, True, False, False]])
        w = competitors(scores, positive, torch.tensor([1]), 3)
        loss = conditional(scores, torch.tensor([1.]), positive, w)
        target = scores[0, :3].logsumexp(0) - scores[0, :2].mean()
        torch.testing.assert_close(loss, target)
        loss.backward()
        self.assertTrue(torch.isfinite(scores.grad).all())
        torch.testing.assert_close(scores.grad[0, 2], scores.grad[0, 3])
        self.assertAlmostEqual(scores.grad.sum().item(), 0., places=6)

    def test_hard_replacement(self):
        initial = torch.tensor([[3., 4., 6., 8., 7.]])
        current = torch.tensor([[9., 8., 0., 4., 5.]])
        positive = torch.tensor([[True, False, False, False, False]])
        a, b = [competitors(x, positive, torch.tensor([2]), 3) for x in (initial, current)]
        self.assertEqual(float((a - b).abs().sum() / 2.), 1.)
