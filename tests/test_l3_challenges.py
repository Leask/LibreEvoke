"""Synthetic attribution and counterfactual pair selection."""

import unittest

import numpy as np

from l2_reference_metrics import signed
from l3_challenges import boundary


class Challenges(unittest.TestCase):
    def test_tied_boundary_included_and_no_positive_rival(self):
        token = np.ones(120)
        token[[0, 1, 2, 3]] = [.3, .8, 1.2, .2]
        teacher = -np.ones(120)
        teacher[0], teacher[2] = -.1, 0.
        row = boundary(teacher, token, np.arange(5), np.array([3, 1, 3, 1, 1]), 10)
        self.assertEqual(row.human.tolist(), [[0, 4]])
        self.assertEqual(len(row.unjudged), 115)
        self.assertEqual(row.protect.tolist(), [[0, 3], [2, 1], [2, 3], [2, 4]])

    def test_inactive_and_ties_are_not_reciprocal(self):
        teacher, token = np.zeros(120), np.zeros(120)
        token[1] = 1.
        row = boundary(teacher, token, np.arange(2), np.array([3, 1]), 100)
        self.assertGreater(row.change.sum(), 0.)
        for array in row[2:]:
            self.assertEqual(array.shape, (0, 2))

    def test_ledger_matches_signed_and_sparse_metrics(self):
        rng = np.random.default_rng(30003)
        for _ in range(50):
            teacher = rng.integers(-6, 6, 137).astype(float)
            token = rng.integers(0, 8, 137).astype(float)
            ids = rng.choice(137, size=6, replace=False)
            labels = np.array([1, 3] * 3)
            truth = ids, labels, np.zeros(len(ids), bool)
            ordered = np.argsort(-token, kind='stable')
            ordered = ordered[token[ordered] > 0.]
            sparse_truth = np.zeros(2)
            for hit in ids[labels == 3]:
                ranks = np.flatnonzero(token[ordered] == token[hit])
                if len(ranks):
                    sparse_truth[0] += sum(1. / np.log2(i + 2) for i in ranks if i < 10) / len(ranks)
                    sparse_truth[1] += (ranks < 100).mean() / 3.
            sparse_truth[0] /= sum(1. / np.log2(i + 2) for i in range(3))
            for j, k in enumerate((10, 100)):
                row = boundary(teacher, token, ids, labels, k)
                diff = signed(teacher, truth, True)[j] - sparse_truth[j]
                self.assertAlmostEqual(row.change.sum(), diff)
                self.assertTrue(set(ids).isdisjoint(row.unjudged[:, 1]))
