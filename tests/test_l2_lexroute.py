"""Single-bucket physical invariants and matched cost."""

import unittest

import numpy as np
from scipy import sparse

from l2_lexroute import address, remap, visits


class RouteTests(unittest.TestCase):
    def test_bit_order(self):
        plane = np.array([[1., -1., 0., -2.], [-2., 1., 1., 2.]])
        codes = address(sparse.eye(2, format='csr'), plane)
        np.testing.assert_array_equal(codes, [5, 14])

    def test_matching_and_work(self):
        d = sparse.csc_matrix([[1., 1., 2.], [1., 0., 4.], [2., 0., 3.]])
        q = sparse.csc_matrix([[0., 2., 1.], [1., 1., 0.]])
        dc, qc = np.array([1, 1, 2]), np.array([2, 1])
        x = remap(q, qc).tocsr()
        real = remap(d, dc)
        fake = remap(d, dc, True)
        np.testing.assert_array_equal((x @ real.T).toarray(), (q @ d.T).toarray() * (qc[:, None] == dc))
        np.testing.assert_array_equal(visits(x, real), [1., 3.])
        np.testing.assert_array_equal(visits(x, fake), visits(x, real))
        self.assertEqual(d.nnz, real.nnz)

    def test_out_of_range(self):
        with self.assertRaises(ValueError):
            remap(sparse.eye(2, format='csc'), np.array([1, 16]))
