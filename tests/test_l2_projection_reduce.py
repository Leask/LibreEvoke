"""L2.79: reproducible score-gap conservation and same-cost controls."""

import unittest

import numpy as np
from scipy import sparse

from l2_projection_reduce import adjust, choose, eliminate, statistics, transform
from l2_projection_save import gate


class QueryBudget(unittest.TestCase):
    def test_zeros_and_frequency_ties(self):
        d = np.array([[0., 1., 2.], [1., 2., 0.], [1., 1., 3.], [0., 0., 0.]])
        slots, scale, corr = statistics(sparse.csc_matrix(d), 2)
        np.testing.assert_array_equal(slots, [1, 0, -1])
        np.testing.assert_allclose(scale, d[:, [1, 0]].std(0))
        np.testing.assert_allclose(corr, np.corrcoef(d[:, [1, 0]].T))

    def test_incremental_equations(self):
        rng = np.random.default_rng(279)
        z = rng.random(12)
        x = rng.random((18, 12))
        h = x.T @ x + .01 * np.eye(len(z))
        for drop in (0, 1, 2, 8, 11, 12):
            keep, weights = eliminate(z, h, np.ones(len(z), 'i8'), drop)
            self.assertEqual(keep.sum(), len(z) - drop)
            np.testing.assert_allclose((h[:, keep] @ weights - h @ z)[keep], 0., atol=1.e-11)

    def test_compensates_duplicate_only(self):
        z = np.array([1., 1., 2.])
        corr = np.array([[1., 1., 0.], [1., 1., 0.], [0., 0., 1.]])
        arms, clip = choose(z, corr, np.ones(3, 'i8'), 1)
        self.assertEqual(clip, (1., 1.))
        for arm, ctrl in [('Joint', 'Mask'), ('Refit', 'Diag')]:
            self.assertEqual(arms[arm][2], 2.)
            self.assertAlmostEqual(arms[arm][:2].sum(), 1. + 1. / 1.01)
            self.assertEqual(arms[ctrl][:2].sum(), 1.)
            np.testing.assert_array_equal(arms[ctrl] > 0., arms[arm] > 0.)

    def test_nonnegative_backoff(self):
        w, t = adjust(np.array([1., 2., 4.]), np.array([True, False, True]), np.array([-2., 7.]))
        self.assertAlmostEqual(t, .3)
        np.testing.assert_allclose(w, [.1, 0., 4.9])

    def test_cold_and_lexical_unchanged(self):
        q = sparse.csr_matrix([[2., 1., 2., 1.], [0., 0., 3., 2.]])
        stats = np.array([0, 1, -1]), np.ones(2), np.eye(2)
        arms, _ = transform(q, np.array([2, 2, 1, 2]), stats, [7, 3])
        for x in arms.values():
            np.testing.assert_array_equal(x.toarray(), [[2., 0., 2., 1.], [0., 0., 3., 2.]])

    def test_gate_not_driven_by_work(self):
        cost = dict(Joint=dict(mean=90, p95=90), Token=dict(mean=100, p95=100))
        diff = {k: dict(ndcg=dict(mean=.005, ci=[.001, .008]), recall=dict(ci=[-.002, .008]))
                for k in ('Mask', 'Token', 'Diag', 'Hybrid')}
        self.assertTrue(gate(cost, diff)['advance'])
        diff['Mask']['ndcg']['ci'][0] = 0.
        self.assertFalse(gate(cost, diff)['advance'])


if __name__ == '__main__':
    unittest.main()
