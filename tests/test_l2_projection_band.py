"""Band slate joins, fixed scales, held exclusion and retrieval gates."""

import unittest

import numpy as np
from scipy import sparse

from l2_projection_band import lookup, pick, replace, standard
from l2_projection_band_eval import CONTROLS, decision, scores


class BandTest(unittest.TestCase):
    def test_join(self):
        ids = np.array([2, 5, 1])
        got = lookup(ids, np.array([[5, 2], [1, 2]]), 6)
        np.testing.assert_array_equal(got, [[1, 0], [2, 0]])
        with self.assertRaisesRegex(Exception, 'Missing'):
            lookup(ids, np.array([3]), 6)
        with self.assertRaisesRegex(Exception, 'Duplicate'):
            lookup(np.array([2, 2]), np.array([2]), 6)

    def test_training_only(self):
        fold = np.arange(10) % 5
        sides = np.array([np.flatnonzero(np.arange(5) != x) for x in fold])
        values = 10 * np.arange(10)[:, None] + sides
        z = dict(sides=sides, selected=values)
        for k in range(5):
            np.testing.assert_array_equal(pick(z, fold, k), np.flatnonzero(fold != k) * 10 + k)
        sides[0] = 0
        with self.assertRaises(AssertionError):
            pick(z, fold, 0)

    def test_normalization(self):
        rng = np.random.default_rng(8501)
        x = rng.standard_normal((12, 32))
        np.testing.assert_allclose(standard(x), standard(4. * x - 5.), atol=1.e-12)
        with self.assertRaisesRegex(Exception, 'variance'):
            standard(np.ones_like(x))

    def test_fixed_human_scale_and_wrong_query(self):
        rng = np.random.default_rng(8502)
        q = sparse.csr_matrix(rng.random((4, 3)))
        doc = sparse.csr_matrix(rng.random((67, 3)))
        b = rng.random((4, 67))
        h = (q @ doc.T).toarray() + b
        tv, dv = rng.random((4, 5)), rng.random((67, 5))
        old = np.tile(np.arange(32), (2, 1))
        new = old + 32
        s, t, w = replace(q, [1, 3], [3, 1], old, new, h, doc, b, tv, dv)
        np.testing.assert_allclose(t, w[::-1])
        scale = .1 * np.sqrt(np.mean(h[1, :32] ** 2))
        np.testing.assert_allclose(s[0, :, 0], h[1, 32:64] / scale)
        np.testing.assert_allclose(s[0, :, 1:], doc[32:64].toarray() * q[1:2].data / scale)

    def test_replay(self):
        q = sparse.csr_matrix(np.ones((33, 1)))
        index = sparse.csc_matrix(np.array([[2.], [1.]]))
        gold = [(np.arange(2), np.array([3, 1]), np.zeros(2, bool))] * 33
        controls = {k: np.tile([1., 1., .2, 1.], (33, 1)) for k in CONTROLS}
        names = (*CONTROLS, 'Band', 'WrongBand')
        out = scores(dict.fromkeys(names, q), index, gold, controls)
        np.testing.assert_array_equal(out['Band'], controls['Human'])
        controls['Human'][-1, 0] = 0.
        with self.assertRaises(AssertionError):
            scores(dict.fromkeys(names, q), index, gold, controls)

    def test_gate(self):
        d = {k: dict(ndcg=dict(mean=.005, ci=[.001, .006]), recall=dict(ci=[-.002, .002]))
             for k in (*CONTROLS, 'WrongBand')}
        self.assertTrue(decision(d)['advance'])
        d['Token']['ndcg']['mean'] = .00199
        self.assertFalse(decision(d)['advance'])
        d['Token']['ndcg']['mean'] = .002
        d['WrongBand']['recall']['ci'][0] = -.00201
        self.assertFalse(decision(d)['advance'])
        del d['Semantic']
        with self.assertRaisesRegex(Exception, 'Missing'):
            decision(d)
