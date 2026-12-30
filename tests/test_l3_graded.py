"""Compare the graded full-corpus diagnostic to explicit tie permutations."""

from itertools import groupby, permutations, product
from math import fsum, log2
import unittest

import numpy as np

from l3_graded import evaluate, frontier


def blocks(scores, width):
    return ((i, scores[i:i + width]) for i in range(0, len(scores), width))


def brute(s, labels, sparse):
    active = sorted((j for j in range(len(s)) if not sparse or s[j] > 0), key=s.__getitem__, reverse=True)
    ties = [list(permutations(g)) for _, g in groupby(active, key=s.__getitem__)]
    y = list(labels.values())
    discount = [1. / log2(i + 2) for i in range(10)]
    ideal = fsum(g * d for g, d in zip(sorted(y, reverse=True), discount)) or 1.
    available = sum(labels.get(j) == 3 for j in active)
    all_good = sum(g >= 2 for g in y)
    records = []
    for perm in product(*ties):
        seq = [labels.get(j, -1) for group in perm for j in group]
        top = seq[:10]
        slots = [discount[i] for i, g in enumerate(top) if g >= 2]
        high = fsum(discount[i] for i, g in enumerate(top) if g == 3)
        weak = fsum(discount[i] for i, g in enumerate(top) if g == 1)
        selected = fsum(slots[:top.count(3)])
        returned = fsum(slots[:available])
        cap = fsum(slots[:y.count(3)])
        rr = next((1. / (i + 1) for i, g in enumerate(top) if g >= 2), 0.)
        dcg = fsum(max(g, 0) * d for g, d in zip(top, discount))
        records.append(dict(ndcg10=dcg / ideal, binary10=fsum(slots) / (fsum(discount[:all_good]) or 1.),
                            mrr10=rr, judged10=sum(g >= 0 for g in top) / 10., weak=weak / ideal,
                            useful_slots=(2 * fsum(slots) + cap) / ideal, within=(selected - high) / ideal,
                            outside=(returned - selected) / ideal, absent=(cap - returned) / ideal,
                            recall100=sum(g >= 2 for g in seq[:100]) / (all_good or 1)))
    return {key: fsum(r[key] for r in records) / len(records) for key in records[0]}


class GradedTests(unittest.TestCase):
    def compare(self, scores, labels, sparse):
        values = np.array(scores, dtype=float)
        observed = evaluate(blocks(values, 3), len(values), list(labels), list(labels.values()), sparse=sparse)
        expected = brute(values, labels, sparse)
        for key, v in expected.items():
            self.assertAlmostEqual(observed[key], v, places=12, msg=key)
        return observed

    def test_multiple_groups_and_partial_last_group(self):
        labels = {10: 2, 2: 1, 4: 0, 3: 2, 0: 3, 8: 3, 9: 2, 12: 3, 13: 3}
        s = [9, 9, 8, 8, 8, 7, 6, 5, 1, 1, 1, 1, .5, 0]
        report = self.compare(s, labels, True)
        for k in ('within', 'outside', 'absent'):
            self.assertGreater(report[k], 0.)
        self.assertEqual(self.compare(s, labels, False)['absent'], 0.)

    def test_tie_randomness_before_oracle(self):
        # One slot for two useful documents: the lone selected document
        # cannot improve through any reordering inside the selected set.
        s = list(range(11, 2, -1)) + [1, 1]
        x = self.compare(s, {9: 2, 10: 3}, True)
        self.assertEqual(x['within'], 0.)
        self.assertGreater(x['outside'], 0.)
        self.assertEqual(x['mrr10'], .1)
        self.assertEqual(x['binary10'], self.compare(s, {9: 3, 10: 2}, True)['binary10'])

    def test_eligible_missing_and_mixed(self):
        for sparse in (False, True):
            for g in ((0, 0), (0, 1), (2, 2), (0, 3), (2, 3)):
                v = self.compare([0., 0., 0.], {1: g[0], 2: g[1]}, sparse)
                self.assertEqual(v['no_gain'], max(g) == 0)
                self.assertEqual(v['no_useful'], max(g) < 2)
                self.assertEqual(v['eligible'], 0 if sparse else 3)
        self.compare([-.5, .1, -.5, -.5, -.5], {1: 1, 2: 3, 4: 3, 0: 2}, False)

    def test_permutation_oracle(self):
        rng = np.random.default_rng(30111)
        for _ in range(36):
            s = rng.permutation([6, 6, 5, 4, 4, 3, 2, 2, 1, 1, 1, 0, 0])
            labels = dict(zip(rng.choice(13, 9, replace=False).tolist(), rng.integers(0, 4, 9).tolist()))
            self.compare(s, labels, True)
            self.compare(s - 3, labels, False)

    def test_stream_preserves_cutoff_multiplicity(self):
        rng = np.random.default_rng(906)
        for s in (np.zeros(3511), rng.integers(-5, 7, 3511).astype(float),
                  np.repeat([0., 1., 0., 2., 3.], 1000)):
            for width in (1, 377, 1000, len(s)):
                ids = np.array([0, 88, len(s) - 1])
                head, extra, observed, size = frontier(blocks(s, width), len(s), ids, False)
                top = np.sort(s)[::-1]
                np.testing.assert_array_equal(head, top[:1000])
                self.assertEqual(extra, (top[1000:] == top[999]).sum())
                self.assertEqual(size, len(s))
                np.testing.assert_array_equal(observed, s[ids])

    def test_million_way_tie(self):
        n = 2303643
        s = np.zeros(n, dtype='f4')
        v = evaluate(blocks(s, 65536), n, [6, n - 1], [3, 2], sparse=False)
        for k in (50, 100, 1000):
            self.assertAlmostEqual(v['recall' + str(k)], k / n, places=14)
        self.assertAlmostEqual(v['judged10'], 2 / n, places=14)
        expected_rr = sum(2 * (n - i) / (n * (n - 1) * i) for i in range(1, 11))
        self.assertAlmostEqual(v['mrr10'], expected_rr, places=14)
        self.assertEqual(evaluate(blocks(s, 65536), n, [6], [3], sparse=True)['recall1000'], 0.)

    def test_same_cutoff_score_different_needed_intervention(self):
        scores = np.arange(110., 0., -1.)
        y = [2, 3]
        inside = evaluate([(0, scores)], 110, [0, 9], y, sparse=True)
        outside = evaluate([(0, scores)], 110, [0, 10], y, sparse=True)
        better = evaluate([(0, scores)], 110, [0, 10], [3, 2], sparse=True)
        scores[10] = 0.
        absent = evaluate([(0, scores)], 110, [0, 10], y, sparse=True)
        self.assertGreater(inside['within'], 0.)
        self.assertEqual(outside['ndcg10'], absent['ndcg10'])
        self.assertEqual(outside['outside'], absent['absent'])
        self.assertGreater(outside['recall100'], absent['recall100'])
        self.assertEqual(outside['recall100'], better['recall100'])
        self.assertEqual(outside['binary10'], better['binary10'])
        self.assertAlmostEqual(better['ndcg10'] - outside['ndcg10'], outside['outside'])

    def test_check_inputs(self):
        for data in ([(1, [1., 1.])], [(0, [2.])], [(0, [1., 2.]), (0, [1.])],
                     [(0, [np.nan, 0.])], [(0, [1., -1.])], [(0, [1., 2., 3.])]):
            self.assertRaises(ValueError, evaluate, data, 2, [1], [0], sparse=True)
        for ids, grades in (([-1], [1]), ([0], [4]), ([1, 1], [1, 2]), ([0, 1], [1]), ([0], [2.])):
            self.assertRaises(ValueError, evaluate, [(0, [0., 1.])], 2, ids, grades, sparse=False)
