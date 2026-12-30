import unittest

import numpy as np

from l2_merge import compare, factors, NAMES, remainder


class MergeTests(unittest.TestCase):
    def test_contrasts(self):
        a = np.array([[1., 2., 3.]])
        b = np.array([[-1., 3., 2.]])
        v, info = factors(a, b)
        np.testing.assert_allclose(v['Mean'], (a + b) / 2)
        np.testing.assert_equal(v['Plus'], -v['Minus'])
        self.assertAlmostEqual(info['control_cosine'], 0.)
        self.assertAlmostEqual(float(np.linalg.norm(v['Plus'])), info['mean_norm'], places=5)

    def test_invalid(self):
        a = np.ones((2, 2))
        for b in (a, -a, a * 2, a * np.nan):
            with self.assertRaises(ValueError):
                factors(a, b)
        with self.assertRaises(ValueError):
            remainder(2, dict(A=[(0, 0, 1)], B=[(0, 0, 1)]))
        np.testing.assert_array_equal(remainder(3, dict(A=[(1, 2, 3)])), [True, False, True])

    def test_both_signs(self):
        z = np.ones(5)
        rows = {k: (z, z * .5, z) for k in (*NAMES, 'zero')}
        work = {k: dict(mean=2, p95=3, count=1) for k in rows}
        rows['Mean'] = (z, z * .6, z)
        rows['Plus'] = (z, z * .65, z)
        self.assertTrue(compare(rows, work)['advance'])
        rows['Minus'] = (z, z * .59, z)
        self.assertFalse(compare(rows, work)['advance'])
