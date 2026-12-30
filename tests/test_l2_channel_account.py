"""Factorial and sign accounting on synthetic posting lists."""

import unittest

import numpy as np
from scipy import sparse

from l2_channel_account import bootstrap, effects, parts, score_one, split_effect


class ChannelTests(unittest.TestCase):
    def test_symmetric_allocation(self):
        self.assertEqual(split_effect(0., 1., 2., 5.), (2., 3., 2.))
        self.assertEqual(split_effect(0., 2., 1., 5.), (3., 2., 2.))

    def test_zero_and_rejected_keys(self):
        masks = parts(np.array([True, False, True, True, True, False]),
                      np.array([0., 1., 0., 1., -1., 2.]), 2)
        np.testing.assert_array_equal(masks[2], [False, True, False, False])
        np.testing.assert_array_equal(masks[3], [True, False, True, False])

    def test_both_orders(self):
        sem = sparse.csc_matrix([[1., 0.], [0., 2.]])
        lex = sparse.csc_matrix([[3., 0.], [0., 5.]])
        masks = parts(np.array([True, False, True, True]), np.array([1., 1., 1., 0.]), 2)
        score = score_one(sem, lex, 1., [0], masks)
        low = 1. / np.log2(3.)
        np.testing.assert_allclose(score[:, 0], [low, 1., low, low, 1., low])
        d = effects(score[None])
        np.testing.assert_allclose(d['positive'] + d['nonpositive'], d['lex_on_B'])
        self.assertLess(d['addition'][0, 0], 0.)
        self.assertGreater(d['removal'][0, 0], 0.)

    def test_empty_lexical_channel(self):
        sem = sparse.csc_matrix([[1.], [1.]])
        lex = sparse.csc_matrix((2, 0))
        masks = parts(np.array([True]), np.array([1.]), 1)
        score = score_one(sem, lex, .1, [0], masks)
        np.testing.assert_allclose(score[:, 0], .5 * (1. + 1. / np.log2(3.)))
        self.assertEqual(bootstrap(effects(score[None]), [1])['addition']['ndcg']['ci'], [0., 0.])
