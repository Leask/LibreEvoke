import unittest

import numpy as np
from scipy import sparse

from l2_transfer_run import same


class Source(unittest.TestCase):
    def test_match(self):
        a = sparse.eye(3, format='csr')
        same(a, a.copy())
        for b in (a[:2], a[:, ::-1], a * .5):
            with self.assertRaises(ValueError):
                same(a, b)

    def test_zero_entries(self):
        a = sparse.csr_matrix(np.array([[0., 1.]]))
        b = sparse.csr_matrix(np.array([[1., 1.]]))
        b.data[0] = 0.
        with self.assertRaises(ValueError):
            same(a, b)
