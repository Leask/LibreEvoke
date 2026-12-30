"""L2.2c controls: no GPU or dataset needed."""

import unittest

import numpy as np
from scipy.sparse import csr_matrix

from l2_factor import ARMS, plan, summarize, turnover


class FactorTest(unittest.TestCase):
    def test_grade_shuffle(self):
        y = np.array([3, 3, 3, 1, 1, 2, 2, 3, 0])
        t = np.arange(9)
        rows, shuffled = plan(y, t, [5, 2, 2], 22022)
        self.assertEqual(rows, [(0, 0, 5), (2, 7, 9)])
        np.testing.assert_equal(np.sort(shuffled[:3]), t[:3])
        np.testing.assert_equal(np.sort(shuffled[3:5]), t[3:5])
        np.testing.assert_equal(shuffled[5:], t[5:])
        np.testing.assert_equal(plan(y, t, [5, 2, 2], 22022)[1], shuffled)

    def test_no_pref(self):
        with self.assertRaises(ValueError):
            plan(np.array([0, 0]), np.zeros(2), [2], 1)

    def test_turnover(self):
        old = csr_matrix([[1., 0., 2.]])
        new = csr_matrix([[2., 1., 0.]])
        got = turnover(old, new, False)
        self.assertEqual((got['added'], got['lost'], got['changed']), (1, 1, 3))
        with self.assertRaises(ValueError):
            turnover(old, new, True)
        self.assertEqual(turnover(old, old * 2, True)['relative_norm'], 1.)

    def test_shuffle_is_required(self):
        y = np.tile([3, 0], 8)
        stats, scores = {}, {}
        for k in ['zero', *ARMS]:
            stats[k] = dict(censored=0., ratios=[1.] * 3)
            z = y.astype(float) if k in ('D', 'T') else -y.astype(float)
            scores[k] = dict(semantic=z, mixed=z)
        r = summarize(scores, y, np.full(8, 2), stats)
        self.assertFalse(r['gates']['effect'])
        self.assertTrue(r['gates']['interaction'])
        self.assertFalse(r['seed_replication'])
        scores.pop('S')
        with self.assertRaises(ValueError):
            summarize(scores, y, np.full(8, 2), stats)


if __name__ == '__main__':
    unittest.main()
