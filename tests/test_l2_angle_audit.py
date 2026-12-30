"""Small exact examples for the CPU receipt replayer."""

from itertools import permutations
import unittest

import numpy as np

from l2_angle_audit import independent, score_check, verify_rows


class ReplayTest(unittest.TestCase):
    def test_exact_tie_straddling_ten(self):
        z = np.r_[np.arange(10, 1, -1), np.ones(3)]
        y = np.r_[np.zeros(9, dtype=int), 3, 1, 2]
        expected = np.mean([g[0] / np.log2(11.) for g in permutations([1., .01, .1])])
        ideal = 1. + .1 / np.log2(3.) + .01 / 2.
        got = independent(z, y, np.array([12]))
        self.assertAlmostEqual(got[0], expected / ideal)
        self.assertAlmostEqual(got[1], 1.5 / 30.)

    def test_pair_fraction_independent_of_storage_precision(self):
        y = np.array([3, 2, 1])
        for dtype in (np.float16, np.float32, np.float64):
            z = np.array([1., 3., 2.], dtype=dtype)
            self.assertEqual(independent(z, y, np.array([3]))[1], 1. / 3.)

    def test_bad_scores(self):
        with self.assertRaises(ValueError):
            score_check({'a': (0., 0.)}, {'a': np.array([2., 1.])}, np.array([3, 1]), np.array([2]))

    def test_changed_rows(self):
        data = [[n, .2, .8] for n in range(199)]
        verify_rows(data, data)
        with self.assertRaises(ValueError):
            verify_rows(data, data[::-1])
        with self.assertRaises(ValueError):
            verify_rows(data, data[:-1])


if __name__ == '__main__':
    unittest.main()
