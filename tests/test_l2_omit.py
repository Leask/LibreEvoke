"""Check both exclusions precede every statistic and the paired estimand."""

import unittest

import numpy as np

from l2_omit import row, solve, summary


class TestOmit(unittest.TestCase):
    def test_exclusion(self):
        x = np.eye(5)
        q = np.ones(5)
        z = np.arange(5.)
        t = -z.copy()
        w = solve(x, q, z, t, (0, 4))
        self.assertFalse(np.array_equal(w, q))
        x[[0, 4]] = 9000
        z[[0, 4]] = [9000, -45000]
        t[[0, 4]] = [-7200, 1000]
        np.testing.assert_array_equal(solve(x, q, z, t, (0, 4)), w)
        np.testing.assert_array_equal(solve(x, q, z, t, (0, 1, 3, 4)), q)

    def test_sparse_rows(self):
        x, q = np.eye(3), np.ones(3)
        z = np.array([0., 0., 1.])
        grades = np.array([2, 1, 0])
        w = solve(x, q, z, -z, ())
        result = row(x, q, z, -z, grades, np.random.default_rng(7), w)
        np.testing.assert_array_equal(result[:, 0], [.5, 0., 0.])
        np.testing.assert_array_equal(result[:, 0], result[:, 4])
        np.testing.assert_array_equal(result[:, 0], result[:, 5])

    def test_equal_query_weight(self):
        values = np.zeros((4, 6))
        values[0, 4] = 1.
        s = summary(values, np.array([1, 3]))
        self.assertEqual(s['gaps']['neither']['mean'], .5)
        self.assertFalse(s['eligible'])
