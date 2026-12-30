"""Physical constraints and aggregate calibration for the FIT ray check."""

import unittest

import numpy as np

from l2_projection_box import moved
from l2_projection_ray import ray


class RayTest(unittest.TestCase):
    def test_saturation(self):
        x = np.array([[-.2, .2], [-.05, .05]])
        y, meta = ray(np.ones_like(x), x, .1)
        np.testing.assert_allclose(y, [[-.25, .25], [-.15, .15]])
        self.assertAlmostEqual(meta['scale'], 3.)
        self.assertEqual(meta['capped'], 1)

    def test_centered_not_clamped(self):
        weights = np.array([[1., 9.]])
        y, _ = ray(weights, np.array([[.09, -.01]]), .045)
        np.testing.assert_allclose(y, [[.45, -.05]])
        np.testing.assert_allclose(moved(weights, y), moved(weights, -y))

    def test_fixed(self):
        x = np.array([[0., 0.], [-.05, .05]])
        y, meta = ray(np.ones_like(x), x, .05)
        np.testing.assert_allclose(y, [[0., 0.], [-.2, .2]])
        self.assertEqual(meta['fixed'], 1)

    def test_zero(self):
        x = np.array([[-.2, .2]])
        np.testing.assert_array_equal(ray(np.ones_like(x), x, 0.)[0], np.zeros_like(x))

    def test_unreachable(self):
        with self.assertRaises(ValueError):
            ray(np.ones((2, 3)), np.zeros((2, 3)), .01)

    def test_invalid(self):
        for bad in (-.001, np.nan, np.inf):
            with self.assertRaises(ValueError):
                ray(np.ones((2, 3)), np.zeros((2, 3)), bad)
        with self.assertRaises(AssertionError):
            ray(np.ones((2, 3)), np.ones((2, 3)), 0.)
