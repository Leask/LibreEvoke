"""Check the sparse decomposition against direct dense calculations."""

import unittest

import numpy as np
from scipy import sparse

from l2_decompose import parts


class TestVariance(unittest.TestCase):
    def test_full_and_local(self):
        q = np.array([[1., 0., 2.], [2., 1., 1.]])
        e = np.array([[1., 0., -1.], [4., 0., -4.], [0., 2., 4.], [0., 1., 0.], [0., 1., 0.]])
        x = parts(sparse.csr_matrix(q), sparse.csr_matrix(e), np.array([2, 3]))
        for i in range(2):
            for key, items in [('pool', e), ('slate', (e[:2], e[2:])[i])]:
                z = q[i] * items
                self.assertAlmostEqual(x[key][i], z.sum(1).var())
                self.assertAlmostEqual(x[key + '_diag'][i], z.var(0).sum())
        self.assertGreater(x['slate_diag'][0], x['slate'][0])
        self.assertLess(x['slate_diag'][1], x['slate'][1])

    def test_no_variance(self):
        q = sparse.csr_matrix([[2.]])
        d = sparse.csr_matrix([[3.], [3.]])
        for a in parts(q, d, np.array([2])).values():
            np.testing.assert_allclose(a, 0.)
        with self.assertRaises(ValueError):
            parts(q, d, np.array([1]))
