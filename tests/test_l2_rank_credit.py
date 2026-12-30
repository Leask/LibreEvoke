"""Sparse supervision is a change of the whole ranked list, not just one answer."""

import unittest

import numpy as np
from scipy import sparse

from l2_rank_credit import DISCOUNT, budgets, differences, intersections, pack, targets


class CreditTest(unittest.TestCase):
    def test_displacement(self):
        scores = np.arange(20., 0., -1.)
        idx = np.array([0, 1, 9, 10, 19])
        y = np.array([[3., 0.], [0., 3.], [1., 1.], [1., 1.], [3., 3.]])
        checks, audited = differences(scores, idx, y, np.zeros(5), True)
        self.assertEqual(audited, 4)
        self.assertGreater(checks[0, 0], 0.)
        self.assertLess(checks[0, 1], 0.)
        np.testing.assert_array_equal(checks[2:], 0.)

    def test_large_boundary_ties(self):
        scores = np.r_[np.full(7, 2.), np.ones(13), 0.]
        idx = np.array([8, 11, 20])
        diff, n = differences(scores, idx, np.array([[1.], [0.], [2.]]), np.zeros(3), True)
        self.assertEqual(n, 2)
        self.assertGreater(diff[0, 0], 0.)
        self.assertEqual(diff[2, 0], 0.)

    def test_random_full_sort(self):
        rng = np.random.default_rng(1001)
        for n in (1, 9, 10, 11, 12, 58, 506):
            scores = rng.integers(0, 5, n).astype(float)
            for _ in range(8):
                idx = rng.permutation(n)[:13]
                y = rng.integers(0, 4, size=(len(idx), 2)).astype(float)
                differences(scores, idx, y, scores[idx] * rng.random(len(idx)), True)

    def test_protected_and_lexical_not_intervened(self):
        q = sparse.csr_matrix(np.ones((1, 36)))
        d = sparse.csr_matrix(np.stack([np.ones(36), np.r_[34., np.zeros(35)]]))
        keys, rank, values = intersections(q, d[:1], 35)
        self.assertEqual(rank[-1], -1)
        self.assertEqual(rank[-2], 35)
        self.assertEqual(len(keys), int(values.sum()))
        selectable = np.ones(35, bool)
        selectable[33] = False
        result, stats = targets(q, d, np.array([36., 34.]), [(0, 4), (1, 1)], selectable, 1, True)
        self.assertEqual([r[1] for r in result], [32, 34])
        self.assertAlmostEqual(sum(r[3] for r in result), (1. - DISCOUNT[1]) / 2.)
        self.assertEqual(stats['positive'], 1)

    def test_quota_and_aggregation(self):
        d = sparse.csr_matrix([[1., 1., .2], [1., 0., 2.]])
        self.assertEqual(budgets(d, 1, 2).tolist(), [[1, 0, 1], [2, 1, 1], [2, 1, 2]])
        rows = [(0, 1, 0, 97, 2., 0., 3.), (1, 1, 0, 97, 1., 1., 3.), (1, 1, 2, 88, 1., 1., 2.)]
        payload, stats = pack(rows, 3, 3)
        self.assertEqual(stats['Rank']['lost'], .75)
        self.assertEqual(stats['Rank']['effective'], 2.)
        np.testing.assert_array_equal(payload['credit'], [[3., 1., 6.], [1., 1., 2.]])
