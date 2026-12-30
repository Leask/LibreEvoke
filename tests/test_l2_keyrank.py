"""Impact calibration, percentile ties and promotion tests."""

import unittest

import numpy as np
from scipy.optimize import check_grad
from scipy.sparse import csr_matrix

from l2_keyrank import ARMS, assess, buckets, features, mapping, objective, pairs, recode, train


class KeyRankTest(unittest.TestCase):
    def test_midranks(self):
        a = np.zeros((1000, 7))
        a[:3, 0] = [3., 1., 2.]
        a[:10, 2] = 4.
        a[:100, 5] = 8.
        x = csr_matrix(a)
        real, sham = buckets(x, 3)
        np.testing.assert_array_equal(real[x.indices == 0], [2, 0, 1])
        self.assertTrue((real[x.indices == 2] == 4).all())
        self.assertTrue((real[x.indices == 5] == 7).all())
        for k in (0, 2, 5):
            np.testing.assert_array_equal(np.sort(real[x.indices == k]), np.sort(sham[x.indices == k]))

    def test_packing(self):
        q = csr_matrix([[1., 2.], [0., 1.]])
        d = csr_matrix([[1., 0.], [3., 7.], [0., 2.]])
        ranks = buckets(d, 4)[0]
        z = features(q, d, ranks, np.array([2, 1]))
        np.testing.assert_allclose(z.sum(1), [1., 17., 2.])
        f = np.arange(1., 10.)
        doc = recode(d, ranks, f, True)
        np.testing.assert_allclose(z @ f, (q[[0, 0, 1]].multiply(doc)).sum(1).A1)

    def test_contrasts(self):
        for arm, p in zip(ARMS, [2, 6, 12, 12, 18, 18], strict=True):
            x = mapping(arm)
            self.assertEqual(x.shape, (18, p))
            np.testing.assert_array_equal(x.sum(1), np.ones(18))
        with self.assertRaises(ValueError):
            pairs(np.ones(3, int), np.array([3]))

    def test_scale_and_gradient(self):
        rng = np.random.default_rng(19)
        y = np.tile([0, 1, 2, 3], 32)
        pair = pairs(y, np.full(32, 4))
        v = rng.random((len(y), 18))
        h = mapping('Word')
        x = (v[pair[0]] - v[pair[1]]) @ h
        args = (x, pair[2], h)
        g = check_grad(lambda t: objective(t, *args)[0], lambda t: objective(t, *args)[1], rng.random(12))
        self.assertLess(g, 1.e-6)
        a, b = [train('Word', m * v, pair) for m in (1., 100.)]
        np.testing.assert_allclose(a['factors'], b['factors'], rtol=2.e-5, atol=2.e-5)
        self.assertLess(a['loss'], a['start'])

    def test_reject_if_only_calibration(self):
        table = {k: np.zeros((3, 20)) for k in (*ARMS, 'zero', 'Weight', 'WeMM')}
        fit = {k: dict(ndcg=float(k == 'Joint')) for k in table}
        table['Joint'][1] += .003
        self.assertTrue(assess(table, fit)['advance'])
        table['Mix'][1] += .003
        self.assertFalse(assess(table, fit)['advance'])
