"""Synthetic child-addressing, label, fit and decision contracts."""

import unittest

import numpy as np
from scipy.sparse import csr_matrix

from l2_bipolar import ARMS, assess, axis, calibration, context, fit, hot, route
from l2_exposure import postings


class PolarityTest(unittest.TestCase):
    def test_binary_projection(self):
        y = np.arange(20)[:, None].astype(float)
        w, cut, _, sign = axis(y, 71)
        self.assertAlmostEqual(abs(w[0]), 1.)
        self.assertAlmostEqual(abs(cut), 9.5)
        self.assertEqual(sign.sum(), 10)
        with self.assertRaises(ValueError):
            axis(np.ones((6, 4)), 0)

    def test_excludes_anchor(self):
        z = csr_matrix([[9., 2., 1.], [2., 2., 1.], [1., 0., 0.]])
        x = context(z, 0, np.ones(3)).toarray()
        np.testing.assert_allclose(x[0], x[1])
        self.assertEqual(x[2].sum(), 0.)
        self.assertEqual(z[0, 0], 9.)

    def test_joint_replay(self):
        rng = np.random.default_rng(42)
        x = rng.random((144, 9)).astype(np.float32)
        x[:, 0] = 1.
        x[:, 1:] *= x[:, 1:] > .6
        d = csr_matrix(x)
        q = d[:5]
        keys = hot(q, d)
        np.testing.assert_array_equal(keys, [0])
        dense = rng.normal(size=(144, 4))
        model = fit(keys, d, dense)
        docs, emit = route(model, q, d, dense[:5], dense)
        self.assertEqual(d.nnz, docs.nnz)
        s = (q @ d.T).toarray()
        for arm in ARMS:
            a = emit(arm, .5, False)
            np.testing.assert_array_equal(postings(a, docs), postings(q, d))
            b = emit(arm, 0., False)
            np.testing.assert_allclose((b @ docs.T).toarray(), s, atol=1.e-6)
            self.assertGreaterEqual(a.data.min(), q.data.min() * .5)
        f = emit('Flip', .5, False)
        t = emit('Student', .5, False)
        np.testing.assert_allclose(((f + t) @ docs.T).toarray(), 2. * s, atol=2.e-6)
        self.assertGreater(np.max(abs((t @ docs.T).toarray() - s)), .01)

    def test_clamped_optimum(self):
        z = np.zeros(4)
        y = np.array([3, 0, 0, 3])
        n = np.array([2, 2])
        self.assertEqual(calibration(z, y, y, n)['beta'], .5)
        self.assertEqual(calibration(z, -y, y, n)['beta'], 0.)
        self.assertEqual(calibration(z, z, y, n)['beta'], 0.)
        shift = np.array([0., 1., 0., 2.])
        b = calibration(z, shift, y, n)['beta']
        self.assertTrue(0 < b < .5)

    def test_no_guide_promotion(self):
        table = {k: np.zeros((3, 20)) for k in (*ARMS, 'zero', 'Weight', 'WeMM')}
        fit = {k: dict(strict=.7 + .01 * (k == 'Student')) for k in table}
        table['Guide'][1] += .005
        self.assertTrue(assess(table, fit)['guide_pass'])
        self.assertFalse(assess(table, fit)['advance'])
        table['Student'][1] += .002
        self.assertTrue(assess(table, fit)['advance'])
        table['Sham'][1] += .003
        self.assertFalse(assess(table, fit)['advance'])
