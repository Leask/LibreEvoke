"""Synthetic tests for the post-prune intervention cube."""

import unittest

import numpy as np
from scipy.sparse import csr_matrix

from l2_drift import bounds, bracket, hybrids, margins


class DriftTest(unittest.TestCase):
    def test_updates(self):
        tiny = 2. ** -24
        x = csr_matrix([[2., 3., 0., 12.]], dtype='f')
        y = csr_matrix([[0., 1., 6., tiny]], dtype='f')
        cube = list(hybrids(x, y))
        for i, q in enumerate(cube):
            expected = [[0. if i & 2 else 2., 1. if i & 1 else 3.,
                         6. if i & 4 else 0., tiny if i & 1 else 12.]]
            np.testing.assert_array_equal(q.toarray(), expected)
            self.assertEqual(q.dtype, x.dtype)
        self.assertEqual(x.nnz, 3)

    def test_shared_effect(self):
        z = np.zeros((8, 5))
        z[[3, 7]] = 1.
        parts = margins(z)
        np.testing.assert_allclose(parts[:, 0], [.5, .5, 0.])
        z[0, 2] = np.nan
        with self.assertRaises(ValueError):
            margins(z)

    def test_work(self):
        raw = csr_matrix([[5., 3., 3., 4.]] * 5)
        old = csr_matrix([[0., 3., 3., 4.]] * 5)
        df = np.array([7, 2, 4, 1])
        target = np.array([0, 4, 7, 10, 16])
        a, b, p, ok = bracket(raw, old, df, target)
        np.testing.assert_array_equal(ok, [1, 1, 1, 1, 0])
        np.testing.assert_allclose(p, [0., .25, 0., 3. / 7., 0.])
        np.testing.assert_array_equal(a[1].toarray(), [[0., 3., 0., 4.]])
        visits = (a.sign() @ df) * (1. - p) + (b.sign() @ df) * p
        np.testing.assert_allclose(visits[ok], target[ok])
        with self.assertRaises(ValueError):
            bracket(raw, 2 * old, df, target)

    def test_incomplete(self):
        x = np.array([.5, 1., np.nan])
        np.testing.assert_allclose(bounds(x, x, np.array([1, 0, 0], bool)), [0., .5])
