"""No real judgments, rankings or model files are used."""

from itertools import combinations
from math import log2
import unittest

import numpy as np
from scipy import sparse

from l3_judgment_gap import PAIRS, bounds, erase, replay, weights


def oracle(row, positive, gated):
    ranked = sorted((x for x in row if not gated or x > 0.), reverse=True)
    gain = recall = 0.
    for doc in positive:
        ranks = [i + 1 for i, score in enumerate(ranked) if score == row[doc]]
        if ranks:
            gain += sum(1 / log2(r + 1) for r in ranks if r <= 10) / len(ranks)
            recall += sum(r <= 100 for r in ranks) / len(ranks)
    return np.array([gain / sum(1 / log2(i + 2) for i in range(min(10, len(positive)))),
                     recall / len(positive)])


def gold(pos, neg):
    return (np.array(pos + neg), np.array([3] * len(pos) + [1] * len(neg)),
            np.zeros(len(pos) + len(neg), dtype=bool))


class Sensitivity(unittest.TestCase):
    def check(self, x, y, pos, neg):
        original, limits, counts = bounds(x, y, gold(pos, neg))
        baseline = [oracle(x, pos, False), oracle(y, pos, True)]
        np.testing.assert_allclose(original, baseline, atol=1.e-13, rtol=0.)
        cases = [baseline[0] - baseline[1]]
        for i in set(range(x.size)) - set(pos + neg):
            cases.append(oracle(x, pos + [i], False) - oracle(y, pos + [i], True))
        expected = np.stack([np.min(cases, axis=0), cases[0], np.max(cases, axis=0)], axis=1)
        np.testing.assert_allclose(limits, expected, atol=1.e-13, rtol=0.)
        return limits, counts

    def test_enumerate_all_additions(self):
        rng = np.random.default_rng(328810)
        for count in (1, 2, 9, 10, 11):
            x = rng.integers(-5, 5, size=137).astype(float)
            y = rng.integers(0, 6, size=137).astype(float)
            idx = rng.permutation(x.size).tolist()
            self.check(x, y, idx[:count], idx[count:count + 6])

    def test_ties_signed_dense_and_zero_sparse(self):
        x, y = -np.ones(125), np.zeros(125)
        actual = weights(x, sparse=False)
        np.testing.assert_allclose(actual[1], .8)
        self.assertFalse(weights(y, sparse=True).any())
        _, counts = self.check(x, y, [123], [0])
        np.testing.assert_array_equal(counts, [[123, 123, 0]] * 2)

    def test_cannot_assign_different_ids_to_each_system(self):
        x = np.arange(1., 124.)
        panel, counts = self.check(x, x.copy(), [122], [1])
        self.assertFalse(panel.any())
        np.testing.assert_array_equal(counts, [[9, 0, 1], [99, 0, 1]])

    def test_outside_both_still_changes_normalization(self):
        x = np.arange(103., 0., -1.)
        y = x.copy()
        y[0] = 0.
        panel, counts = self.check(x, y, [0], list(range(1, 102)))
        np.testing.assert_allclose(panel[1], [.5, 1., 1.])
        self.assertLess(panel[0, 0], 1.)
        np.testing.assert_array_equal(counts, [[0, 0, 1]] * 2)

    def test_fully_judged_and_no_imaginary_outside(self):
        x = np.array([3., 1., 2.])
        y = np.array([0., 1., 2.])
        panel, counts = self.check(x, y, [0], [1, 2])
        self.assertFalse(counts.any())
        self.assertTrue((panel == 1.).all())
        # The one unknown has positive dense and no sparse credit.
        # Allowing a fictitious outside ID would give a .5 recall gap.
        panel, _ = self.check(x, y * 0., [0], [1])
        self.assertTrue((panel[1] == 1.).all())

    def test_invalid(self):
        x = np.ones(101)
        for invalid in (gold([1], [1]), gold([101], [2]), gold([1], []),
                        (np.arange(2), np.array([1, 3]), np.array([False, True]))):
            with self.assertRaises(ValueError):
                bounds(x, x, invalid)
        for bad in (-x, x * np.nan, x.astype('f'), x[:-1]):
            with self.assertRaises(ValueError):
                bounds(x, bad, gold([1], [2]))

    def test_min_edits_against_subsets(self):
        rng = np.random.default_rng(2812)
        for offset in (-1., -.04, .06, 1.):
            panel = np.sort(rng.uniform(-.4, .4, size=(8, 3)), axis=1) + offset
            sign = np.sign(panel[:, 1].mean())
            worst = 0 if sign > 0. else 2
            possible = []
            for m in range(9):
                for indices in combinations(range(8), m):
                    updated = panel[:, 1].copy()
                    updated[list(indices)] = panel[list(indices), worst]
                    if sign * updated.mean() <= 1.e-12:
                        possible.append(m)
            self.assertEqual(erase(panel), min(possible, default=None))
        self.assertEqual(erase(np.array([[-1., 0., 1.]])), 0)
        self.assertEqual(erase(np.array([[-.2, -.1, 0.], [-.3, -.2, 0.]])), 2)


def fixture():
    rng = np.random.default_rng(30323)
    n, m = 3, 121
    q = sparse.csr_matrix(np.ones((n, 66)))
    token = q.copy()
    token.data.reshape(n, 66)[:, :2] = [1.125, .875]
    post = sparse.csr_matrix(rng.integers(0, 3, size=(66, m)).astype(float))
    cosines = rng.integers(-4, 4, size=(n, m - 4)).astype(float)
    slots = np.arange(m) % (m - 4)
    truth = [gold([0, m - 4], [9]), gold([80], [33]), gold([50], [39])]
    tables = {}
    for (a, b), query in zip(PAIRS, (token, q), strict=True):
        dense = cosines[:, slots].copy()
        if b == 'Hybrid':
            dense += .25 * (q[:, 64:] @ post[64:]).toarray()
        for key, matrix in ((a, dense), (b, (query @ post).toarray())):
            tables[key] = np.stack([oracle(row, ids[labels == 3], key == b)
                                    for row, (ids, labels, _) in zip(matrix, truth, strict=True)])
    return (q, token, post, truth, cosines, slots, None, None, tables, [post.nnz] * n,
            .25, np.array([0, 1, 0]), np.array([[0, 0], [1, 0], [1, 1]]))


class Replay(unittest.TestCase):
    def test_grouped_and_aligned(self):
        inputs = fixture()
        result = replay(inputs)
        for a, b in PAIRS:
            arm = result[f'{a}_minus_{b}']
            diff = inputs[8][a] - inputs[8][b]
            for i, key in enumerate(('ndcg10', 'recall100')):
                observed = arm[key]['observed']
                self.assertAlmostEqual(observed['mean'], diff[:, i].mean())
                samples = [diff[[0, 2], i].mean(), diff[:, i].mean(), diff[1, i]]
                np.testing.assert_allclose(observed['ci'], np.quantile(samples, [.025, .975]),
                                           atol=1.e-12, rtol=0.)

    def test_cannot_hide_offsetting_corruption(self):
        inputs = fixture()
        for key in PAIRS[0]:
            inputs[8][key][0, 1] += .01
        with self.assertRaises(AssertionError):
            replay(inputs)
        inputs = fixture()
        inputs[9][0] -= 1
        with self.assertRaises(ValueError):
            replay(inputs)


if __name__ == '__main__':
    unittest.main()
