import unittest

import numpy as np

from l2_keepprice_review import direct


class Replay(unittest.TestCase):
    def test_tail_cut(self):
        ndcg, recall = direct(np.r_[np.arange(99., 0., -1.), np.full(3, .5)], [99])
        self.assertEqual(ndcg, 0.)
        self.assertAlmostEqual(recall, 1 / 3)

    def test_head_cut(self):
        ndcg, recall = direct(np.r_[np.ones(11), np.zeros(95)], [0, 23])
        self.assertAlmostEqual(ndcg, sum(1. / np.log2(np.arange(2, 12))) / 11 / (1 + 1 / np.log2(3)))
        self.assertEqual(recall, .5)
