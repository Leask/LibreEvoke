"""Cross-half isolation and macro averaging."""

import unittest

import numpy as np

from l2_halves import paired, split, fit


class TestHalf(unittest.TestCase):
    def test_layout(self):
        a, b = split(9, 0)
        self.assertEqual(a.tolist(), [1, 3, 5, 7])
        self.assertEqual(b.tolist(), [0, 2, 4, 6, 8])
        c, d = split(9, 1)
        np.testing.assert_array_equal(a, d)
        np.testing.assert_array_equal(b, c)
        with self.assertRaises(ValueError):
            split(7, 0)

    def test_isolation(self):
        x = np.eye(8)
        q, z, t = np.ones(8), np.arange(8.), -np.arange(8.)
        old = fit(x, q, z, t, 0, np.random.default_rng(7))
        x[::2] = z[::2] = t[::2] = np.nan
        new = fit(x, q, z, t, 0, np.random.default_rng(7))
        for a, b in zip(old, new, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_query_weight(self):
        x = np.array([np.nan, .5, 1., .5, np.nan, np.nan])
        np.testing.assert_array_equal(paired(x), [.5, .75])
        with self.assertRaises(ValueError):
            paired(x[:-1])
