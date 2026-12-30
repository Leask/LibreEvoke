"""Budget and coverage guards independent of model weights."""

import unittest

import numpy as np
from scipy import sparse

from l2_antique_encode import batches, bounds, validate


class EncodingTest(unittest.TestCase):
    def test_coverage(self):
        for n in (1940, 4096, 403666):
            ticks = bounds(n)
            self.assertEqual(ticks, sorted(set(ticks)))
            self.assertEqual((ticks[0], ticks[-1]), (0, n))
        x = np.array([1, 2, 4, 4, 2, 2, 3, 9])
        take = list(batches(x, 9, 3))
        self.assertTrue(all(len(i) <= 3 and x[i].max() * len(i) <= 9 for i in take))
        np.testing.assert_array_equal(np.concatenate(take), np.argsort(x, kind='stable'))

    def test_invalid(self):
        x = sparse.csr_matrix((np.ones(65), (np.zeros(65), np.arange(65))), shape=(1, 32768))
        pool = np.zeros((1, 768))
        pool[0, 0] = 1.
        length = np.array([12])
        validate(x, pool, length, 'document')
        self.assertRaisesRegex(ValueError, 'Budget', validate, x, pool, length, 'query')
        self.assertRaisesRegex(ValueError, 'Pool', validate, x, pool * 0., length, 'document')
