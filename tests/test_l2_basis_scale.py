"""Analytic scale and sign controls."""

import unittest

import numpy as np

from l2_basis_scale import decompose


class TestScale(unittest.TestCase):
    def test_rescale(self):
        x = np.array([-1., 0., 1.])
        a, b, s, h, r = decompose(x, x * 2 + 4, np.arange(3))
        self.assertAlmostEqual(a - b, s)
        self.assertAlmostEqual(h, 0.)
        self.assertAlmostEqual(r, 2.)

    def test_reverse(self):
        x = np.array([-1., 0., 1.])
        a, b, s, h, r = decompose(x, -x, np.arange(3))
        self.assertAlmostEqual(a - b, h)
        self.assertLess(h, 0.)
        self.assertAlmostEqual(s, 0.)
        self.assertAlmostEqual(r, 1.)

    def test_flat(self):
        with self.assertRaises(ValueError):
            decompose(np.zeros(3), np.arange(3), np.arange(3))


if __name__ == '__main__':
    unittest.main()
