"""Small cases for semantic cap, competition effects and the next-step decision."""

import unittest

import numpy as np
from scipy import sparse

from l2_projection_budget import decide, decompose, trim


class BudgetCase(unittest.TestCase):
    def test_truncate_ties_and_short_support(self):
        rows = sparse.csr_matrix([[0., 1., 1., 4.], [0., 0., 2., 0.]])
        before = rows.toarray()
        got = trim(rows, 2)
        np.testing.assert_array_equal(got.toarray(), [[0., 1., 0., 4.], [0., 0., 2., 0.]])
        np.testing.assert_array_equal(rows.toarray(), before)

    def test_same_final_result_hides_different_effects(self):
        a, b = np.array([5., 4., 2.]), np.array([3., 1., 0.])
        labels = np.array([0, 1]), np.array([3, 1]), np.zeros(2, bool)
        full, cut, harm, saved = decompose(a, b, labels, True)
        self.assertLess(harm[0], 0.)
        self.assertGreater(saved[0], 0.)
        np.testing.assert_allclose(full, cut)
        np.testing.assert_allclose(saved, -harm)
        np.testing.assert_array_equal(a, [5., 4., 2.])
        np.testing.assert_array_equal(b, [3., 1., 0.])

    def test_lost_positive(self):
        labels = np.array([0, 1]), np.array([3, 1]), np.zeros(2, bool)
        _, _, lost, saved = decompose(np.array([1., 1.]), np.array([0., 1.]), labels, True)
        np.testing.assert_array_equal(saved, np.zeros(4))
        self.assertEqual(lost[1], -1.)

    def test_cost_alone_cannot_advance(self):
        cost = {k: dict(postings=n, mean=n, p95=n) for k, n in [('D192', 10.), ('D96', 8.)]}
        stats = {k: dict(ndcg=dict(mean=.006, ci=[.001]), recall=dict(ci=[-.001]))
                 for k in ('TokenCut', 'Cross', 'Compact')}
        self.assertTrue(decide(stats, cost, 1.)['advance'])
        stats['TokenCut']['recall']['ci'][0] = -.003
        self.assertFalse(decide(stats, cost, 1.)['advance'])
        self.assertTrue(decide(stats, cost, 1.)['refit'])
        self.assertFalse(decide(stats, cost, .99)['refit'])


if __name__ == '__main__':
    unittest.main()
