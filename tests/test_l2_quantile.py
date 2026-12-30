import itertools
import unittest

import numpy as np

from l2_quantile import assess, rearrange, schedule, support, unit


class QuantileTests(unittest.TestCase):
    def test_closest_permutation(self):
        x = np.array([6., 8., 1., -3., 7.])
        y = np.array([0, 3, 2, 2, 0])
        z, n = rearrange(x, y)
        i, j = np.where(y[:, None] > y)
        self.assertEqual(n, 0)
        self.assertTrue((z[i] > z[j]).all())
        np.testing.assert_array_equal(np.sort(x), np.sort(z))
        for p in itertools.permutations(x):
            v = np.array(p)
            if (v[i] > v[j]).all():
                self.assertGreaterEqual(np.square(v - x).sum(), np.square(z - x).sum())

    def test_tied_source(self):
        t = np.array([3., 0., 3., 1.])
        y = np.array([2, 3, 2, 3])
        q, n = rearrange(t, y)
        self.assertEqual(n, 2)
        np.testing.assert_array_equal(q, [.5, 3., .5, 3.])
        p = np.array([3, 2, 1, 0])
        np.testing.assert_array_equal(rearrange(t[p], y[p])[0], q[p])

    def test_sham_histogram(self):
        t, y = np.array([7., 4., 3., 8., 9.]), np.array([0, 3, 0, 3, 3])
        a, info = schedule([t], [y])
        self.assertEqual(info['quant_ties'], 0)
        self.assertEqual(info['reversals'], 1)
        for k in np.unique(y):
            g = y == k
            x = a['Quant'][0][g]
            np.testing.assert_array_equal(np.sort(x), np.sort(a['Shuffle'][0][g]))
            np.testing.assert_allclose(x.mean(), a['Means'][0][g])
        with self.assertRaises(ValueError):
            support(info)

    def test_metrics(self):
        x, z = np.array([1., 2., 3.]), np.array([2., 1., 3.])
        p = dict(zero=z, Quant=x, Means=x, Pool=z, Shuffle=z)
        result = assess(p, [x], np.array([0, 2, 3]), np.array([3]), 0)
        self.assertTrue(result['advance'])
        self.assertAlmostEqual(result['stats']['Quant']['fixed'], 1 / 3)
        self.assertFalse(assess(p, [x], np.array([0, 2, 3]), np.array([3]), 1)['advance'])
        np.testing.assert_allclose(unit(x), unit(3 * x + 7))
        np.testing.assert_array_equal(unit(np.ones(3)), np.zeros(3))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            rearrange(np.array([3., np.nan]), np.array([0, 3]))
        with self.assertRaises(ValueError):
            rearrange(np.array([4., 8.]), np.array([2, 2]))
