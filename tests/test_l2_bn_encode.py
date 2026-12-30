"""Ranking is resolved before rounding, with no support change."""

import unittest

import numpy as np
from scipy import sparse

from l2_sw_encode import quantize


class RoundingTest(unittest.TestCase):
    def test_no_reselection(self):
        x = sparse.csr_matrix([[1., 1.00001, .3], [3.5, 3.5, 1.]])
        y = quantize(x, 1)
        self.assertEqual(y.indices.tolist(), [1, 0])
        self.assertEqual(y.data.tolist(), [1., 3.5])
        self.assertEqual(y.data.dtype, np.float32)
        self.assertEqual(x.nnz, 6)

    def test_underflow_not_a_free_deletion(self):
        with self.assertRaisesRegex(ValueError, 'FP16 range'):
            quantize(sparse.csr_matrix([[1.e-10]]), 1)
