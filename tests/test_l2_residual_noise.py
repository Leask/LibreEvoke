"""Verify analytic loss with all masks; check gradient and support."""

from itertools import product
import unittest

import torch

from l2_residual_noise import objective, parts
from l2_transfer_fit import extend


class ResidualTest(unittest.TestCase):
    def test_expected_noise(self):
        w = torch.tensor([[.7, .6, .4]], dtype=torch.double)
        x = torch.tensor([[.8, .7, .2]], dtype=torch.double, requires_grad=True)
        d = torch.tensor([[[2., 1., 7.], [.2, 1., 4.], [1., 0., 8.]]], dtype=torch.double)
        valid = torch.tensor([[True, True, False]])
        tau = torch.tensor([[.3]], dtype=torch.double)
        y = torch.tensor([[.1, -.4, 3.]], dtype=torch.double)
        mse, variance = parts(x, w, d, tau, valid, y)
        masks = torch.tensor(list(product([0., 2.], repeat=3)), dtype=torch.double)
        explicit = (((x - w) * masks) @ d[0] / tau - y)[:, :2].square().mean()
        torch.testing.assert_close(mse + variance, explicit)
        torch.testing.assert_close(torch.autograd.grad(mse + variance, x)[0],
                                   torch.autograd.grad(explicit, x)[0])
        t = dict(base=w, docs=d, tau=tau, valid=valid)
        torch.testing.assert_close(objective(t, w, 'Robust', y), objective(t, w, 'Plain', y))

    def test_key_control(self):
        import numpy as np

        x = torch.zeros(1, 2, 772)
        base = torch.ones(1, 2)
        keys = np.array([[0, 1]])
        table = np.eye(2, 64)
        perm = np.array([1, 0])
        y = extend(x, base, keys, table, perm, 'Robust')
        z = extend(x, base, keys, table, perm, 'Identity')
        torch.testing.assert_close(y, z.flip(1))
        self.assertEqual(y[0, 0, 772].item(), 1.)
