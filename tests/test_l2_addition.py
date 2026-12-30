"""Synthetic tests for fixed-anchor, one-word interventions."""

import unittest

import numpy as np
from scipy import sparse

from l2_addition import additions, choice, decision, outcomes


class AdditionTests(unittest.TestCase):
    def test_new_positive_and_tie(self):
        base = np.r_[np.ones(120), 0.]
        lex = sparse.csc_matrix((np.array([2., 1.]), ([120, 120], [0, 1])), shape=(121, 2))
        scores = additions(base, lex, 1., [120], verify=True)
        np.testing.assert_allclose(scores[:2], [[0., 0.], [1., 1.]])
        self.assertAlmostEqual(scores[2, 1], 100 / 121)

    def test_empty(self):
        score = additions(np.zeros(3), sparse.csc_matrix((3, 0)), 1., [1], verify=True)
        np.testing.assert_array_equal(score, [[0., 0.]])

    def test_noop_and_first(self):
        allow = np.array([False, True, True])
        self.assertEqual(choice(np.array([5., 0., -1.]), allow), 0)
        self.assertEqual(choice(np.array([5., .2, .2]), allow), 2)

    def test_empty_query_offsets_and_disagreement(self):
        result = outcomes(np.array([1., 2., -1., 3.]), np.array([True, False, True, True]),
                          np.array([1, 0, 2, 1, 0]), np.array([-.1, 1., 1., 0.]))
        self.assertEqual(result['live_queries'], 3)
        self.assertEqual(result['gain_queries'], 2)
        self.assertEqual(result['harm_queries'], 1)
        self.assertEqual(result['wrong_sign'], 1)
        self.assertEqual(result['omitted_queries'], 2)
        self.assertEqual(result['harmful_keep'], 1)

    def test_all_conditions_required(self):
        data = dict(feasible=dict(ndcg=dict(mean=.015, ci=[.006, .024])),
                    over_complete=dict(ndcg=dict(mean=.004)))
        fg = dict(gain_queries=128, harm_queries=128)
        self.assertFalse(decision(fg, data)['passed'])
        data['over_complete']['ndcg']['mean'] = .005
        self.assertTrue(decision(fg, data)['passed'])
