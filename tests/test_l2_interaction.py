"""Synthetic token score controls and calibration scope."""

import unittest

import numpy as np
from scipy import sparse

from l2_interaction import compare, fit, judge, rotate, scores


class TestInteraction(unittest.TestCase):
    def test_token_boundaries(self):
        x = np.eye(2)
        d = np.vstack([x, x[0], -x])
        for mat in (np.asarray, sparse.csr_matrix):
            peak, avg = compare(mat(x), mat(d), np.array([2, 1, 2]))
            np.testing.assert_allclose(peak, [1., .5, 0.])
            np.testing.assert_allclose(avg, [.5, .5, -.5])

    def test_role_rotation(self):
        np.testing.assert_array_equal(rotate([2, 1, 1, 3]), [3, 2, 0, 1])
        with self.assertRaises(ValueError):
            rotate([1])
        q = np.eye(2)
        v = scores(q, q, [1, 1], [1, 1], np.ones(2, int))
        np.testing.assert_allclose(v['max'], 1.)
        np.testing.assert_allclose(v['other'], 0.)

    def test_identity(self):
        g = np.tile([1, 0], 16)
        sizes = np.full(16, 2)
        x = np.column_stack([g, -g]).astype(float)
        w = fit(x, g, sizes)
        self.assertGreater(w[0], 0.)
        self.assertAlmostEqual(w[1], 0.)
        with self.assertRaises(ValueError):
            fit(x * 0, g, sizes)
        xs = {k + '_' + m: x[:, 0] for k in ('A', 'H') for m in ('max', 'mean', 'other')}
        xs['base'] = x[:, 1]
        a = judge(xs, g, sizes, 8)
        self.assertFalse(a['checks']['controls'])
        g[16:] = 1 - g[16:]
        b = judge(xs, g, sizes, 8)
        self.assertEqual(a['coefs'], b['coefs'])
        self.assertNotEqual(a['stats'], b['stats'])
