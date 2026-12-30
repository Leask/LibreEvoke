"""Synthetic checks for L2.18a."""

import unittest

import numpy as np
from scipy import sparse

from l2_curve import decide, encode, features, fit, pairs, prune


class CurveTest(unittest.TestCase):
    def test_corpus_thresholds(self):
        d = np.zeros((100, 5))
        for j, n in enumerate([2, 3, 20, 21, 100]):
            d[:n, j] = 1.
        kept, rms, bins = prune(sparse.csr_matrix(d))
        np.testing.assert_allclose(rms, np.sqrt(d.mean(axis=0)))
        np.testing.assert_array_equal(bins, [0, 1, 1, 2, 2])
        self.assertEqual(kept.nnz, 46)
        self.assertEqual(kept[:, 4].nnz, 0)
        with self.assertRaises(ValueError):
            prune(sparse.csr_matrix(-d))

    def test_decomposition(self):
        d = sparse.csr_matrix([[1., 2., .5], [0., 0., .5], [0., 3., .5]])
        q = sparse.csr_matrix([[3., 2., .25], [1., 1., 1.]])
        kept, rms, bins = prune(d)
        x = features(q, kept, np.array([2, 1]), rms, bins)
        w = np.array([1., 1., 1., 1., 1.75, .75])
        actual = encode(kept, rms, bins, w)
        np.testing.assert_array_equal(actual.indices, kept.indices)
        np.testing.assert_allclose(x @ w, (actual.toarray() * q.toarray()[[0, 0, 1]]).sum(1),
                                   rtol=1.e-3)
        np.testing.assert_allclose(x.sum(1), [3., 0., 3.])
        with self.assertRaises(ValueError):
            encode(kept, rms, bins, np.zeros(6))

    def test_equal_mass_and_sham(self):
        x = np.eye(6)
        y = np.array([0, 1, 2, 3, 0, 2])
        s = np.array([2, 3, 1])
        a, b, n = pairs(x, np.zeros(6), y, s)
        self.assertEqual(n, 2)
        self.assertEqual(len(a), 4)
        np.testing.assert_allclose([b[0] ** 2, b[1:] @ b[1:]], [.5, .5])
        sham = pairs(x, np.zeros(6), y, s, sham=True)[0]
        np.testing.assert_array_equal(sham, pairs(x, np.zeros(6), y, s, sham=True)[0])
        np.testing.assert_array_equal(np.abs(sham).sum(0), np.abs(a).sum(0))
        np.testing.assert_array_equal(y, [0, 1, 2, 3, 0, 2])
        with self.assertRaises(ValueError):
            pairs(x, np.zeros(6), y * 0, s)

    def test_bounded_minimum(self):
        b = np.array([0., 4., .5, 1., 1.6, 2.])
        r = fit(np.eye(6), b, 1)
        np.testing.assert_allclose(r['coef'], np.clip(b, .5, 2.))
        self.assertLess(r['loss'], r['raw_loss'])
        linear = fit(np.eye(6), b, 1, linear=True)
        np.testing.assert_allclose(linear['coef'], [2., 2., .75, .75, 1.8, 1.8])

    def test_gate(self):
        def report():
            row = dict(mean=.0015, ci=[.0005, .0025])

            def work(n):
                return dict(postings=n, work=dict(mean=n, p95=n), touched=dict(mean=n), empty=0)

            return dict(stats=dict(Curve=work(7), zero=work(10)),
                        diffs={k: dict(ndcg=row, strict=row, known_e_100=row)
                               for k in ('zero', 'Raw', 'Sham', 'Linear')})
        markets = dict(jp=report(), es=report())
        self.assertTrue(decide(markets)['advance'])
        markets['es']['stats']['Curve']['empty'] = 1
        self.assertFalse(decide(markets)['advance'])
        markets['es'] = report()
        markets['jp']['diffs']['Linear']['ndcg'] = dict(mean=0.)
        self.assertFalse(decide(markets)['advance'])
