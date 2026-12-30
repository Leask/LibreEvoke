"""Synthetic exact feature pooling and conditional information tests."""

import unittest

import numpy as np
from scipy import sparse

from l2_token_budget import groups, kl, ownership


class TokenBudgetTest(unittest.TestCase):
    def test_pool_and_chain(self):
        w = np.array([[3., 1., 2., 0.]])
        x = np.array([[2., 2., 2., 0.]])
        h = np.array([[[1., 0.], [0., 1.], [2., 0.], [7., 7.]]])
        winner = sparse.csr_matrix([[3, 0, 3, 0, 4]])
        keys = np.array([[0, 2, 4, 0]])
        owner = ownership(winner, [0], keys, w)
        pooled, docs, goal, both, count = groups(w, h, x, owner)
        np.testing.assert_array_equal(pooled, [[4., 2.]])
        np.testing.assert_array_equal(docs, [[[.75, .25], [2., 0.]]])
        self.assertTrue(both[0])
        self.assertEqual(count[0], 2)
        self.assertAlmostEqual(kl(goal, pooled)[0], 0.)
        self.assertGreater(kl(x, w)[0], 0.)
        y = np.array([[2.25, .75, 3., 0.]])
        _, _, z, _, _ = groups(w, h, y, owner)
        self.assertAlmostEqual(kl(z, pooled)[0], kl(y, w)[0])
