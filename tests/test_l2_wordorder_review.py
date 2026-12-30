import unittest

import numpy as np

from l2_wordorder_review import contrasts, one


class Review(unittest.TestCase):
    def test_tie_at_cut(self):
        y = np.zeros(11, dtype=np.uint8)
        y[-1] = 3
        ndcg, win = one(y, np.ones(len(y)))
        self.assertAlmostEqual(ndcg, sum(1. / np.log2(np.arange(2, 12))) / 11)
        self.assertEqual(win, .5)

    def test_unsigned_and_flat(self):
        self.assertEqual(one(np.array([0, 3], dtype=np.uint8), np.array([1., 3.])), (1., 1.))
        ndcg, win = one(np.array([0, 0]), np.array([3., 1.]))
        self.assertEqual(ndcg, 0.)
        self.assertTrue(np.isnan(win))

    def test_independent_interactions(self):
        d = contrasts(dict(teacher=7, teacher_rev=4, blank=1, lexical=2,
                           english=6, english_rev=2, multi=4, multi_rev=3))
        self.assertEqual(d['english_interaction'], -1)
        self.assertEqual(d['multi_interaction'], 2)
        self.assertEqual(len(d), 11)
