import unittest

import numpy as np
from scipy import sparse

from l2_view_anchor import calibration, front, visit


class TestAnchor(unittest.TestCase):
    def test_folds(self):
        x = np.arange(1., 25.).reshape(12, 2)
        folds = np.arange(12) % 5
        expected = calibration(x, folds, 10)
        x[folds == 2] = 30.
        x[10:] = 100.
        actual = calibration(x, folds, 10)
        self.assertEqual(actual[2], expected[2])
        self.assertNotEqual(actual[1], expected[1])

    def test_front(self):
        row = np.array([1., 2., 2., 3., 2., 1., 0.])
        np.testing.assert_array_equal(front(row, 3), [3, 1, 2])
        q = sparse.csr_matrix([[3., 1.], [0., 0.]])
        np.testing.assert_array_equal(visit(q, q.T.tocsr()), [2., 0.])
