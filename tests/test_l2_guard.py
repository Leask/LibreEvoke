"""Check the trust metric, scoring equivalence and retirement rule."""

import unittest

import numpy as np
from scipy import sparse

from l2_guard_fit import evidence
from l2_guard_eval import compare
from l2_guard import P, bins, features, frontier, pair_rows, qualify, train


class GuardTest(unittest.TestCase):
    def test_excludes_all_labels_and_breaks_boundary_ties(self):
        scores = np.array([4., 3., 9., 3., 5., 5., 3.])
        np.testing.assert_array_equal(frontier(scores, [0, 2], 3), [4, 5, 1])
        with self.assertRaises(ValueError):
            frontier(scores, np.arange(len(scores)), 1)

    def test_rank_and_df_boundaries(self):
        keys = np.arange(34)[::-1]
        df = np.full(34, 9)
        df[:3] = [10, 99, 100]
        y = bins(keys, np.ones(34), df, 1000, width=33)[::-1]
        np.testing.assert_array_equal(y[[0, 1, 2, 3, 4, 15, 16, 31, 32, 33]],
                                      [1, 1, 2, 0, 3, 3, 6, 6, 9, 12])

    def test_deployable_feature_sum(self):
        d = sparse.csr_matrix([[1., 0., 7., 4.], [3., 0., 5., 2.], [0., 0., 0., 2.]])
        columns = np.array([2, 0])
        weights = np.array([.2, .5])
        groups = np.array([1, 12])
        ix = np.array([2, 0, 1])
        x = features(d, ix, columns, weights, groups)
        w = np.linspace(.75, 1.25, P)
        np.testing.assert_allclose(x @ w, d[ix][:, columns] @ (weights * w[groups]))

    def test_pair_gradient_and_equal_drift(self):
        rng = np.random.default_rng(24)
        raw = rng.random((3, 6, P))
        pairs = [pair_rows(row[:3], np.array(y)) for row, y in
                 zip(raw, [[1, 2, 3], [1, 1, 2], [1, 1, 1]], strict=True)]
        u, stats, c, g = train(raw, pairs)
        self.assertEqual(stats['summary']['pairs'], 5)
        self.assertEqual(stats['summary']['informative'], 2)

        def loss(t):
            return np.mean([np.logaddexp(0., -v @ t).mean() for v in pairs if len(v)])

        ones = np.ones(P)
        v = rng.normal(size=P)
        finite = (loss(ones - 1.e-6 * v) - loss(ones + 1.e-6 * v)) / 2.e-6
        self.assertAlmostEqual(finite, g @ v, places=7)
        for step in u.values():
            delta = raw @ step
            differences = delta[:, :, None] - delta[:, None, :]
            cost = (differences ** 2).mean() / 2.
            self.assertAlmostEqual(cost, stats['summary']['budget'] ** 2)
            self.assertAlmostEqual(cost, step @ c @ step)
            self.assertLessEqual(np.linalg.norm(step), .2500000001)
            self.assertGreater(step @ g, 0.)

    def test_degeneracy_is_fatal(self):
        with self.assertRaises(ValueError):
            train(np.ones((2, 3, P)), [np.ones((1, P))] * 2)

    def test_no_promotion_without_direction_and_recall(self):
        arms = ('Hybrid', 'Semantic', 'Plain', 'Diagonal', 'Misaligned')
        good = {k: dict(ndcg=dict(mean=.005, ci=[.001, .006]), recall=dict(ci=[-.002, .01])) for k in arms}
        self.assertTrue(qualify(good)['advance'])
        good['Plain']['ndcg']['mean'] = .001
        self.assertFalse(qualify(good)['advance'])
        good['Plain']['ndcg']['mean'] = .005
        good['Semantic']['recall']['ci'][0] = -.003
        self.assertFalse(qualify(good)['advance'])

    def test_replay(self):
        rng = np.random.default_rng(401)
        q = sparse.csr_matrix(rng.uniform(.1, 1., size=(2, 5)))
        x = sparse.csc_matrix(rng.uniform(.1, 1., size=(128, 5)))
        bg, pairs = evidence(q, x, [[(4, 1), (7, 4), (12, 2)], [(9, 4)]])
        self.assertEqual(bg.shape, (2, 100, P))
        self.assertEqual([len(a) for a in pairs], [3, 0])
        np.testing.assert_allclose((bg.sum(2) ** 2).mean(1), [1., 1.])

    def test_cluster_interval(self):
        arm = np.ones((531, 4))
        groups = np.r_[np.arange(529), 0, 1]
        result = compare(dict(Guard=arm, Hybrid=.75 * arm), groups)
        self.assertEqual(result['Hybrid']['recall']['ci'], [.25, .25])
