"""Check the linear oracle independently, then bounded quadratic cases."""

from itertools import product
import unittest

import numpy as np

from l2_repair_solver import feasible, linear, solve


class CertificateTest(unittest.TestCase):
    def test_vertices(self):
        rng = np.random.default_rng(7)
        w = rng.uniform(size=(30, 6))
        w[0, 2:] = 0.
        g = rng.normal(size=w.shape)
        selected = linear(w, g)
        feasible(w, selected)
        vertices = np.array(list(product((1., 4.), repeat=6)))
        for a, b, s in zip(w, g, selected, strict=True):
            choices = vertices * a[None, :]
            costs = (choices @ b) * a.sum() / choices.sum(1)
            self.assertAlmostEqual(s @ b, costs.min())

    def test_bounds(self):
        w = np.ones((4, 2))
        h = np.array([[[1., 0.], [0., 1.]]] * 4)
        h[3] = 0.
        target = np.array([[.4, -.4], [1., -1.], [0., 0.], [.4, -.4]])
        x, err = solve(w, h, target, np.ones_like(target, dtype=bool), steps=5)
        np.testing.assert_allclose(x, [[1.4, .6], [1.6, .4], [1., 1.], [1., 1.]])
        np.testing.assert_allclose(err[:, 1], [0., .16, 0., .16], atol=1.e-10)
        np.testing.assert_allclose(err[:, 2], err[:, 1], atol=1.e-10)

    def test_ignores_padding(self):
        w = np.array([[1., 1., 0.]])
        h = np.array([[[1., 0.], [0., 3.], [1., 1.]]])
        x, err = solve(w, h, np.array([[.5, 3.]]), np.array([[True, False]]), steps=2)
        np.testing.assert_allclose(x, [[1.5, .5, 0.]])
        self.assertAlmostEqual(err[0, 1], 0.)
