import unittest

import numpy as np
from scipy import sparse

from l2_budget import lexical as reference
from l2_gap import lexical, masked, moments


class GapTests(unittest.TestCase):
    def test_second_moment(self):
        d = np.array([[3., 1., 0.], [1., 0., 0.], [0., 2., 0.]])
        df, var = moments(sparse.csr_matrix(d))
        np.testing.assert_array_equal(df, [2, 2, 0])
        diffs = d[:, None, :] - d[None, :, :]
        np.testing.assert_allclose(2 * var, np.mean(diffs ** 2, axis=(0, 1)))

    def test_budget_and_ties(self):
        q = sparse.csr_matrix([[3., 2., 1., 9.], [0., 0., 0., 1.]])
        df, var = np.array([3, 3, 1, 0]), np.array([.01, 1., .2, 0.])
        for k, j in [('Gap', 1), ('Impact', 0), ('Rare', 2)]:
            v = masked(q, df, var, k)
            self.assertEqual(v.nnz, 1)
            self.assertEqual(v[0, j], q[0, j])
        q = sparse.csr_matrix([[1., 1.]])
        self.assertEqual(masked(q, df[:2], var[:2], 'Impact')[0, 0], 1.)

    def test_skip_not_stop(self):
        q = sparse.csr_matrix([[3., 1., 2.]])
        v = masked(q, np.array([5, 2, 2]), np.ones(3), 'Impact')
        np.testing.assert_array_equal(v.toarray(), [[0., 1., 2.]])

    def test_lexical(self):
        qs = ['uno uno', 'bis tres']
        docs = ['uno dos dos', 'uno', 'tres dos', 'bis']
        q, d = lexical(qs, docs, 'es')
        expected = reference(qs, docs, np.array([2, 2]), 2, 'es')
        np.testing.assert_allclose((q @ d.T).toarray()[[0, 0, 1, 1], np.arange(4)], expected)
