"""Synthetic score-space and paired control checks, CPU only."""

import unittest

import numpy as np
import torch

from l2_angle import ARMS, angular, emphasis, probe, summarize


class AngleTest(unittest.TestCase):
    def test_actual_derivative(self):
        z = torch.tensor([1., .5, -1., 3., 0.], dtype=torch.float64, requires_grad=True)
        y = torch.tensor([3, 2, 0, 0, 2])
        x = probe(z, y)
        self.assertGreater(x['radial2'], 0.)
        self.assertAlmostEqual(x['f2'], x['p2'] + x['radial2'])
        def direct(v):
            return angular(v, y, 'P')[0]

        self.assertTrue(torch.autograd.gradcheck(direct, z))
        self.assertAlmostEqual(direct(z).item(), direct(13. * z + 1.7).item())

    def test_degenerate(self):
        y = torch.tensor([1, 0])
        x = probe(torch.tensor([8., 10.]), y)
        self.assertLess(x['p2'], 1.e-22)
        with self.assertRaises(ValueError):
            angular(torch.ones(2), y, 'F')
        with self.assertRaises(ValueError):
            angular(torch.arange(2.), y, 'N')
        with self.assertRaises(ValueError):
            angular(torch.arange(2.), y * 0, 'R')

    def test_no_extra_information(self):
        rng = np.random.default_rng(44)
        s, offset = rng.standard_normal((2, 25))
        y = np.arange(25) % 4
        w, u, stats = emphasis(s, offset, 4. + .05 * s - 7. * offset, y, rng)
        np.testing.assert_array_equal(w, u)
        self.assertEqual(stats['doubled'], 0)
        self.assertEqual(stats['changed'], 0)

    def test_pair_strata(self):
        rng = np.random.default_rng(88)
        s, offset, d = rng.standard_normal((3, 30))
        y = np.arange(30) % 4
        w, u, stats = emphasis(s, offset, d, y, rng)
        self.assertGreater(stats['changed'], 0)
        i, j = np.where(y[:, None] > y)
        z = s + offset
        key = np.stack([y[i], y[j], np.sign(z[i] - z[j])], axis=1)
        for group in np.unique(key, axis=0):
            mask = (key == group).all(axis=1)
            self.assertEqual(w[mask].sum(), u[mask].sum())
        v, _, _ = emphasis(s, offset, d + s + offset, y, rng)
        np.testing.assert_equal(v, w)
        grad_z = torch.tensor(z, requires_grad=True)
        loss, _ = angular(grad_z, torch.tensor(y), 'R', torch.tensor(w))
        x = (z - z.mean()) / z.std()
        self.assertAlmostEqual(loss.item(), np.average(np.logaddexp(0., x[j] - x[i]), weights=w))
        loss.backward()
        self.assertAlmostEqual(grad_z.grad.detach().numpy() @ z, 0.)

    def test_gate(self):
        y = np.tile([3, 0], 12)
        n = np.full(12, 2)
        stats = {k: dict(ratios=[1.] * 3) for k in ARMS}
        arrays = {}
        for arm in ['C', 'zero', *ARMS]:
            x = y.astype(float) if arm == 'R' else -y.astype(float)
            arrays[arm] = dict(semantic=x, mixed=x)
        self.assertTrue(summarize(arrays, stats, y, n, 64)['eligible']['R'])
        self.assertFalse(summarize(arrays, stats, y, n, 63)['eligible']['R'])
        stats['R']['ratios'][-1] = 1.03
        self.assertFalse(summarize(arrays, stats, y, n, 100)['eligible']['R'])
        del arrays['N']
        with self.assertRaises(ValueError):
            summarize(arrays, stats, y, n, 100)


if __name__ == '__main__':
    unittest.main()
