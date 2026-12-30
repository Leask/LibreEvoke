"""Exact cases for the conditional random-coverage expectation."""

import unittest

import numpy as np
from scipy import sparse

from l2_occupancy import occupancy


class OccupancyTest(unittest.TestCase):
    def test_same_df_different_coverage(self):
        q = sparse.csr_matrix([[2., 1.]])
        y = np.array([3, 0, 0, 1])
        d = sparse.csr_matrix([[1., 2.], [1., 1.], [0., 0.], [0., 0.]])
        other = sparse.csr_matrix([[1., 0.], [1., 0.], [0., 1.], [0., 1.]])
        a, b = [occupancy(q, x, np.array([4]), y) for x in (d, other)]
        self.assertEqual(a['hits'], b['hits'])
        self.assertEqual(a['random'], .75)
        self.assertEqual(b['random'], .75)
        self.assertEqual(a['covered'], .5)
        self.assertEqual(b['covered'], 1.)
        self.assertEqual(a['exact_hits'], 2.)
        self.assertEqual(b['exact_one'], 1.)

    def test_product_limits(self):
        q = sparse.csr_matrix([[1.], [0.]])
        d = sparse.csr_matrix([[1.], [2.]])
        a = occupancy(q, d, np.array([1, 1]), np.array([3, 3]))
        self.assertEqual(a['random'], .5)
        self.assertEqual(a['exact_zero'], .5)


if __name__ == '__main__':
    unittest.main()
