import unittest

import numpy as np
from scipy import sparse

from l2_marginal import columns, gate, interventions, metric, scale


class Marginal(unittest.TestCase):
    def test_zero_and_cut(self):
        y = metric(np.ones(125), [0, 1])
        self.assertAlmostEqual(y[0, 1], .8)
        self.assertAlmostEqual(y[0, 2], 2 * 99 / 125)
        self.assertEqual(metric(np.zeros(125), [1])[0].tolist(), [0.] * 3)
        self.assertAlmostEqual(metric(np.r_[1., .5, 0.], [0])[0, 0], 1.)

    def test_nonnegative_lower_bound_and_gold_above_and_below(self):
        rng = np.random.default_rng(23901)
        for n in [20, 101, 850]:
            a = sparse.csc_matrix(rng.integers(0, 5, (n, 11)).astype(float))
            b = sparse.csc_matrix(rng.integers(0, 4, (n, 3)).astype(float))
            _, delta, count = interventions(a, b, .27, [0, n - 1], verify=True)
            self.assertEqual(delta.shape, (14, 2))
            self.assertLessEqual(count, n)

    def test_changes_only_in_winner(self):
        d = sparse.csc_matrix([[1., 0.], [0., 1.]])
        q = sparse.csr_matrix([[1., 2.]])
        z, diff, _ = interventions(columns(d, q, 0), sparse.csc_matrix((2, 0)), 1., [0], True)
        self.assertGreater(diff[0, 0], 0.)
        self.assertLess(diff[1, 0], 0.)
        self.assertEqual(z[1], 1.)

    def test_scale_excludes_readout(self):
        d = sparse.csc_matrix(np.eye(10))
        q = sparse.csr_matrix([[1.] * 10, [5.] * 10])
        self.assertEqual(scale(q, d, [0]), 1.)

    def test_no_signal_is_not_eligible(self):
        self.assertFalse(gate(np.zeros((300, 3)), np.ones(300, int), np.zeros((300, 2)))['passed'])
