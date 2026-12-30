"""Small exact comparisons for discrete cost allocation."""

import itertools
import unittest

import numpy as np
from scipy import sparse

from l2_allocate import compress, decide, frontier, render, solve


class AllocationTest(unittest.TestCase):
    def test_ties_and_implicit_zeros(self):
        v = np.array([1., 3., 1., 2.])
        k, errors, means = frontier(v, 6)
        np.testing.assert_array_equal(k, [0, 1, 2, 4])
        for count, error, mean in zip(k, errors, means, strict=True):
            tail = np.sort(np.r_[0., 0., v])[:6 - count]
            self.assertAlmostEqual(mean, tail.mean())
            self.assertAlmostEqual(error, tail.var() * len(tail))
        self.assertEqual(frontier(v, 4)[1][-1], 0.)

    def test_bound_and_penalized_solution(self):
        k = np.array([0, 1, 3, 0, 2, 3])
        err = np.array([9., 3., 0., 8., 1., 0.])
        w = np.array([2., .5])
        freq = np.array([3, 4])
        for target in range(22):
            j, r = solve(k, err, np.array([0, 3, 6]), w, freq, target)
            grid = list(itertools.product(range(3), range(3, 6)))
            choices = [(freq @ k[list(c)], (w * freq) @ err[list(c)]) for c in grid]
            optimum = min(v for cost, v in choices if cost <= target)
            self.assertLessEqual(r['lower'], optimum + 1.e-10)
            self.assertGreaterEqual(r['objective'], optimum)
            self.assertLessEqual(freq @ k[j], target)
            best = min(v + cost * r['price'] for cost, v in choices)
            self.assertAlmostEqual(r['objective'] + r['spent'] * r['price'], best)

    def test_tie_crossing_rejected(self):
        c = sparse.csc_matrix([[1., 3.], [1., 1.], [1., 2.]])
        with self.assertRaises(ValueError):
            render(c, np.array([1, 1]), np.zeros(2))
        a = render(c, np.array([0, 1]), np.array([1., 1.5]))
        np.testing.assert_allclose(a.toarray(), [[0., 1.5], [0., 0.], [0., 0.]])

    def test_spend_and_unvisited(self):
        q = sparse.csr_matrix([[3., 1., 0.], [1., 0., 0.]])
        d = sparse.csr_matrix([[1., 6., 3.], [3., 2., 1.], [5., 2., 2.], [7., 0., 4.]])
        arms, budget = compress(q, d)
        for name, row in budget.items():
            self.assertLessEqual(row['spent'], budget['Cap']['spent'])
            self.assertEqual(q.getnnz(axis=0) @ arms[name].getnnz(axis=0), row['spent'])
            np.testing.assert_allclose(arms[name][:, 2].toarray(), arms['Cap'][:, 2].toarray())
        with self.assertRaises(ValueError):
            decide({})
