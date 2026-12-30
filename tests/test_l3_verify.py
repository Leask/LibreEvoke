"""Cross-check counts and grouped intervals without the original evaluator."""

import hashlib
import unittest

import numpy as np

from l3_verify import ARMS, FIELDS, verify


class Gates(unittest.TestCase):
    def setUp(self):
        self.group = np.array([0, 1, 1, 2])
        self.frozen = self.group.copy()
        self.draws = np.array([[0, 0, 1], [1, 2, 2], [0, 1, 2]])
        rng = np.random.default_rng(30004)
        self.tables = {k: rng.random((4, 4)) for k in ARMS}
        means, hashes, pairs = {}, {}, {}
        for i, a in enumerate(ARMS):
            x = self.tables[a]
            hashes[a] = hashlib.sha256(x).hexdigest()
            means[a] = dict(zip(FIELDS, x.mean(0), strict=True))
            for b in ARMS[i + 1:]:
                delta = x - self.tables[b]
                metrics = {}
                for key, y in zip(FIELDS, delta.T, strict=True):
                    values = [np.concatenate([y[self.group == g] for g in draw]).mean() for draw in self.draws]
                    metrics[key] = dict(mean=y.mean(), ci=np.percentile(values, [2.5, 97.5]),
                                        wins=(y > 1.e-9).sum(), losses=(y < -1.e-9).sum())
                pairs[a + '_vs_' + b] = metrics
        self.meta = dict(means=means, table_sha=hashes, differences=pairs)

    def check(self):
        verify(self.tables, self.group, self.draws, self.meta, frozen_groups=self.frozen)

    def test_complete(self):
        self.check()

    def test_same_mean_wrong_queries(self):
        self.tables['Token'] = self.tables['Token'][::-1]
        with self.assertRaises(ValueError):
            self.check()

    def test_grouping_changed(self):
        # This permutation leaves the percentile interval unchanged.
        self.group = self.group[::-1]
        with self.assertRaises(AssertionError):
            self.check()

    def test_paired_intervals_changed(self):
        self.group = self.frozen = np.array([0, 1, 2, 1])
        with self.assertRaises(AssertionError):
            self.check()

    def test_pair_missing(self):
        del self.meta['differences']['Token_vs_WeMM']
        with self.assertRaises(ValueError):
            self.check()

    def test_win_drift(self):
        self.meta['differences']['Band_vs_Semantic']['strict']['wins'] += 1
        with self.assertRaises(ValueError):
            self.check()
