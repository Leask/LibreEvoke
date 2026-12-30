"""Local score-space identities and falsifiable transfer gates."""

import unittest

import numpy as np

from l2_relative import KEYS, relative, summary


class TestRelative(unittest.TestCase):
    def test_odd(self):
        z = np.array([2., 1., -1., .2])
        y = np.array([3, 1, 1, 0])
        v = relative(z, y)
        self.assertAlmostEqual(v.sum(), 0.)
        self.assertAlmostEqual(v @ z, 0.)
        self.assertGreater(v @ -y, 0.)
        np.testing.assert_allclose(-v, relative(5 * z + 3, 3 - y))
        i, j = np.where(y[:, None] > y)
        g = z[i] - z[j]
        np.testing.assert_allclose(np.logaddexp(0., -g) - np.logaddexp(0., g), -g)

    def test_two_items(self):
        y = np.array([1, 0])
        np.testing.assert_array_equal(relative(y, y), [0., 0.])
        np.testing.assert_array_equal(relative(np.zeros(2), y), [-.5, .5])

    def test_gate(self):
        a = np.zeros((167, 2, len(KEYS)))
        a[:, :, KEYS.index('relative')] = .2
        self.assertTrue(summary(a)['eligible'])
        a[:, 0, KEYS.index('relative')] = -.01
        self.assertFalse(summary(a)['eligible'])
        with self.assertRaises(ValueError):
            summary(a[1:])
