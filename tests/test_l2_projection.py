"""Independent synthetic gradient, spectral and compilation tests."""

import unittest

import numpy as np
import torch

from l2_projection import ARMS, RADIUS, guard, objective, solve, transform, vertex


class TestProjection(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(27501)
        a = rng.normal(size=(2, 9, 6, 4))
        a /= np.linalg.norm(a, axis=-1, keepdims=True)
        x = rng.normal(size=(2, 9, 32))
        x = (x - x.mean(2, keepdims=True)) / x.std(2, keepdims=True)
        self.inputs = tuple(map(torch.from_numpy, (
            *a, rng.uniform(.01, 1., size=(9, 6)), rng.normal(size=(9, 4, 7)),
            np.full((9, 4), 1. / 36.), rng.normal(size=(9, 32, 7)), *x)))
        self.z = torch.from_numpy(rng.normal(size=(4, 4)) * .02)

    def test_bound_and_adjoint(self):
        v = vertex(self.z)
        self.assertAlmostEqual(float(torch.linalg.matrix_norm(v, ord=2)), RADIUS)
        self.assertAlmostEqual(float(torch.sum(self.z * v)),
                               -RADIUS * np.linalg.norm(self.z.numpy(), ord='nuc'))
        h, e, w = self.inputs[:3]
        for token in (h, h.mean(1, keepdim=True)):
            delta = transform(v, token, e, w)
            self.assertLessEqual(float(delta.abs().max()), .5 + 1.e-12)
            torch.testing.assert_close((delta * w).sum(1), torch.zeros_like(w[:, 0]))
            scores = ((e @ v) * token).sum(2)
            scores -= ((scores * w).sum(1) / w.sum(1))[:, None]
            torch.testing.assert_close(delta, scores)

    def test_gradients(self):
        for arm in ARMS:
            fun = objective(arm, self.inputs)
            z = self.z.clone().requires_grad_(True)
            self.assertTrue(torch.autograd.gradcheck(lambda w: fun(w)[0], (z,), atol=1.e-7, rtol=1.e-6))

    def test_full_training(self):
        human = None
        for arm in ARMS:
            z, steps, report = solve(arm, self.inputs, human)
            if arm == 'Human':
                human = z
            self.assertLessEqual(report['human'], 1.e-10)
            self.assertLessEqual(float(torch.linalg.matrix_norm(z, ord=2)), .25 + 1.e-10)
            self.assertTrue((np.diff(steps[:, 0]) <= 0.).all())
            self.assertTrue(1 <= report['steps'] <= 32)

    def test_boundary(self):
        def fun(x):
            return None, x.square().sum(), None

        z = torch.ones((4, 4), dtype=torch.float64)
        w, fraction = guard(fun, z, z * 0., 1.)
        self.assertAlmostEqual(fraction, .25)
        self.assertAlmostEqual(float(w.square().sum()), 1.)


if __name__ == '__main__':
    unittest.main()
