import unittest

import numpy as np
import torch

from l2_wins import ARMS, FOLDS, judge, objective


class WinsTests(unittest.TestCase):
    def setUp(self):
        self.y = torch.tensor([3, 1, 1, 0, 3])
        self.z = torch.tensor([1., 2., 1., -1., 4.], requires_grad=True, dtype=torch.float64)

    def test_identity(self):
        i, j = torch.where(self.y[:, None] > self.y)
        b = torch.tensor([3., -1., -1., -4., 3.], dtype=torch.float64)
        z, y = self.z, self.y
        x = -(z[i] - z[j]).sum() / (b.norm() * (z - z.mean()).norm())
        torch.testing.assert_close(objective(z, y, 'Wins'), x)
        torch.testing.assert_close(objective(4 * z + 1., y ** 2, 'Wins'), x)
        torch.testing.assert_close(objective(z, y, 'Logistic'), torch.logaddexp(z[j] - z[i], z[i] * 0).mean())

    def test_radial(self):
        z = self.z
        a, b = [objective(z, self.y, k) for k in ('Wins', 'Stop')]
        torch.testing.assert_close(a, b)
        ga, gb = [torch.autograd.grad(v, z)[0] for v in (a, b)]
        u = z - z.mean()
        torch.testing.assert_close(ga, gb - u * ((u @ gb) / (u @ u)))
        self.assertAlmostEqual(ga.sum().item(), 0.)
        self.assertAlmostEqual((ga @ z).item(), 0.)
        self.assertGreater(abs((gb @ z).item()), .1)

    def test_fail_closed(self):
        for arm in ARMS:
            with self.assertRaises(ValueError):
                objective(self.z, self.y * 0, arm)
            with self.assertRaises(ValueError):
                objective(self.z * 0, self.y, arm)

    def test_direction(self):
        keys = (*ARMS, 'zero')
        u = np.ones(4)
        folds = {f: {k: (u, .4 * u, .5 * u) for k in keys} for f in FOLDS}
        work = {f: {k: dict(mean=10, p95=12, count=100) for k in keys} for f in FOLDS}
        for f in FOLDS:
            folds[f]['Wins'] = (u, .6 * u, .5 * u)
        self.assertTrue(judge(folds, work)['advance'])
        folds['B']['Wins'] = (u, .39 * u, .5 * u)
        self.assertFalse(judge(folds, work)['checks']['directions'])
        work['B']['Wins']['p95'] = 13
        self.assertFalse(judge(folds, work)['checks']['cost'])
