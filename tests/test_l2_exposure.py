"""Exposure controls: missing judgments, ties, and channel accounting."""

import unittest

import numpy as np
from scipy import sparse

from l2_budget import lexical
from l2_exposure import bm25, exposure, fraction, pool, postings


class ExposureTest(unittest.TestCase):
    def test_zero_scores(self):
        z = np.zeros(200)
        np.testing.assert_allclose(fraction(z, slice(None), 10), .05)
        m = exposure(z, 100, 103, np.array([3, 1, 0]))
        np.testing.assert_allclose(m, [.5, .05, .985, .985, .005])

    def test_boundary(self):
        z = np.r_[np.ones(9), .5, .5, np.zeros(90)]
        m = exposure(z, 9, 11, np.array([0, 1]))
        self.assertTrue(np.isnan(m[0]))
        self.assertAlmostEqual(m[1], 0.)
        self.assertAlmostEqual(m[2], .9)
        self.assertAlmostEqual(m[4], .05)
        with self.assertRaises(ValueError):
            fraction(z, slice(None), len(z) + 1)

    def test_bm25_and_count(self):
        qs = ['abc abc', 'ab', 'xyz']
        ds = ['ab', 'ab ab', 'abc', 'zzz', 'a', 'abc abc']
        lengths = np.array([2, 3, 1])
        q, d = bm25(qs, ds)
        z = (q @ d.T).toarray()
        expected = lexical(qs, ds, lengths, 3, 'jp')
        np.testing.assert_allclose(z[np.repeat(np.arange(3), lengths), np.arange(6)], expected)
        np.testing.assert_equal(postings(q, d), [6, 4, 0])

    def test_common_pool(self):
        q = sparse.csr_matrix(np.eye(3))
        d = sparse.csr_matrix(np.eye(3)[np.arange(150) % 3])
        v = (q @ d.T).toarray()
        rows = np.repeat(np.arange(3), 50)
        base = v[rows, np.arange(150)]
        refs = dict(lexical=base, sparse=base, dense=base)
        scales = dict(hybrid=dict(alpha=1., scale=dict(matched=1., lexical=1.)),
                      dense=dict(alpha=1., dense=1., lexical=1.))
        args = (np.full(3, 50), np.full(150, 3), dict(lexical=(q, d), sparse=(q, d)), refs, scales)
        got = pool(*args, dense=(q.toarray(), d.toarray()))
        self.assertEqual(got['visits']['hybrid']['mean'], 100)
        self.assertEqual(got['reached']['hybrid']['mean'], 50)
        self.assertEqual(got['reached']['both']['mean'], 50)
        self.assertEqual(got['known_e_100_changes']['hybrid-dense']['mean'], 0.)
        refs['sparse'] = base + 1.
        with self.assertRaises(ValueError):
            pool(*args)


if __name__ == '__main__':
    unittest.main()
