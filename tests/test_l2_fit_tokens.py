"""Unpadded owner alignment and missing-key safety."""

import unittest

import numpy as np
from scipy import sparse

from l2_fit_tokens import locations, same_owners


class TestOwners(unittest.TestCase):
    def test_compact_offsets(self):
        orig = sparse.csr_matrix([[0, 2, 1], [1, 0, 1]], dtype='uint16')
        np.testing.assert_array_equal(locations(orig, np.array([0, 2, 3])), [1, 0, 2, 2])
        with self.assertRaises(ValueError):
            locations(orig, np.array([0, 1, 3]))
        with self.assertRaises(ValueError):
            locations(orig, np.array([1, 3, 5]))

    def test_missing_and_moved(self):
        orig = sparse.csr_matrix([[0, 2, 1], [1, 0, 1]], dtype='uint16')
        next_ = sparse.csr_matrix([[1, 2, 0], [2, 0, 1]], dtype='uint16')
        self.assertEqual(same_owners(orig, next_), 2)
        self.assertEqual(same_owners(orig, orig.copy()), 4)
