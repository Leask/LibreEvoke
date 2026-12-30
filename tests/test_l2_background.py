"""Exact gradient and support checks against independent dense objectives."""

import unittest

import numpy as np
from scipy import sparse
import torch

from l2_background import (Dot, Head, adjust, csr, distribution, fold_z, objective,
                           pack_weights, pad, shuffle_tokens, temperature)


class TestFullGradient(unittest.TestCase):
    def test_dense_reference(self):
        d = torch.tensor([[1., 0.], [0., 2.], [2., 1.], [0., 0.], [.1, 4.]], dtype=torch.float64)
        x = sparse.csr_matrix(d.numpy())
        dual = [csr(m, 'cpu', torch.float64) for m in (x, x.T)]
        gold, valid = map(torch.from_numpy, pad([[0, 1], [3]]))
        front, use = map(torch.from_numpy, pad([[1, 2], [2, 3, 4]]))
        temp = torch.tensor([2., 1.], dtype=d.dtype)
        t = torch.tensor([[3., 1., 20.], [0., 0., 0.]], dtype=d.dtype)
        for local, teach in ((True, None), (False, None), (False, t)):
            w = torch.tensor([[1., 2.], [.4, .7]], dtype=d.dtype, requires_grad=True)
            logits = Dot.apply(w, *dual)
            loss = objective(logits, temp, gold, valid, front, use, local, teach)
            dense = w @ d.T / temp[:, None]
            a = dense[0, :3] if local else dense[0]
            b = dense[1, 2:] if local else dense[1]
            ref = a.logsumexp(0) - dense[0, :2].mean() + b.logsumexp(0) - dense[1, 3]
            if teach is not None:
                prior = torch.tensor([1., -1.], dtype=d.dtype).softmax(dim=0)
                ref = ref - prior @ dense[0, 1:3].log_softmax(0) - dense[1, 2:].log_softmax(0).mean()
            ref = ref * .5
            torch.testing.assert_close(loss, ref)
            torch.testing.assert_close(torch.autograd.grad(loss, w)[0], torch.autograd.grad(ref, w)[0])

    def test_mass_and_padding(self):
        weights = torch.tensor([[1., 4., 1., 0.]])
        sem = torch.tensor([[True, True, False, False]])
        z = torch.tensor([[-2., 3., 1., 15.]], requires_grad=True)
        changed = adjust(z, weights, sem)
        self.assertAlmostEqual(changed[sem].sum().item(), 5., places=5)
        cols = torch.tensor([[2, 1, 4, 5]])
        x = pack_weights(cols, changed, 5)
        self.assertEqual(x.shape, (1, 5))
        self.assertEqual(int((x != 0).sum()), 3)
        (x[:, 2] + x[:, 4]).sum().backward()
        self.assertEqual(float(z.grad[0, 3]), 0.)
        self.assertTrue(torch.isfinite(z.grad).all())
        y = Head()(torch.randn(1, 4, 15), torch.randn(1, 4, 768), weights, sem)
        torch.testing.assert_close(y, torch.tensor([[1., 4., .5, 0.]]))

    def test_strict_folds(self):
        data = torch.tensor([[[0.], [1.]], [[10.], [2.]]])
        mask = torch.tensor([[True, False], [True, True]])
        z, mean, _ = fold_z(data, mask, torch.tensor([0]))
        self.assertEqual(mean.item(), 0.)
        self.assertEqual(z[1, 0].item(), 5.)
        self.assertTrue((temperature(torch.ones(2, 100)) > 0).all())
        p = distribution(torch.zeros(2, 2), mask)
        torch.testing.assert_close(p, torch.tensor([[1., 0.], [.5, .5]]))

    def test_token_groups(self):
        data = np.arange(12).reshape(2, 6)
        sem = data % 6 < 3
        used = data % 6 != 5
        x = shuffle_tokens(data, used, sem)
        for i in range(2):
            np.testing.assert_array_equal(np.sort(x[i, :3]), data[i, :3])
            np.testing.assert_array_equal(np.sort(x[i, 3:5]), data[i, 3:5])
            self.assertEqual(x[i, 5], data[i, 5])
