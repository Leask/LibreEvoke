"""Data-free checks for FiQA dense references."""

import unittest

import numpy as np

from l2_fitdense import dense_metric, exposure, replace_tail, validate
from l2_marginal import metric


class TestDense(unittest.TestCase):
    def test_all_rows_compete(self):
        x = -np.arange(117, dtype=float)
        x[9:11] = -9.
        x[99:101] = -99.
        pos = [0, 9, 99]
        np.testing.assert_allclose(dense_metric(x, pos), metric(x + 120, pos)[0, :2])
        np.testing.assert_allclose(dense_metric(np.zeros(110), [0])[1], 100 / 110)

    def test_bad_rows(self):
        x = np.eye(2, 1024, dtype=np.float32)
        validate(x, 2)
        for bad in (x.astype(float), x[:, :32], x * .5):
            with self.assertRaises(ValueError):
                validate(bad, 2)
        with self.assertRaises(ValueError):
            dense_metric(np.array([np.nan, 1.]), [1])

    def test_tail(self):
        ids = np.array([2, 5])
        arr = replace_tail(np.zeros(6), ids, np.array([10, 11]), np.array([2, 4]))
        np.testing.assert_array_equal(arr, [0, 0, 2, 0, 0, 4])
        for changed, new in ((ids, [1, 3]), (ids[::-1], [3, 4]), ([2, 2], [1, 2]), ([1, 6], [1, 2])):
            with self.assertRaises(ValueError):
                replace_tail(np.zeros(6), np.array(changed), np.array(new), np.zeros(2))

    def test_overlap_keeps_denominator(self):
        actual = exposure(['A', 'A', ' b ', 'no'], ['A', '\uff22'])
        self.assertEqual(actual, dict(listed=2, questions=4, exact=2, normalized=3))
