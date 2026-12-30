"""No off-fold opponents or auxiliary promotion for D96 distillation."""

import unittest

import numpy as np

from l2_projection_refit import compact_split, gate, restore_target


class CompactFit(unittest.TestCase):
    def test_opponents_rebuilt_and_isolated(self):
        scores = np.tile(np.arange(40), (20, 1)).astype(float)
        known = [(np.array([2 * i, 2 * i + 1]), None) for i in range(20)]
        split = dict(fold=np.r_[np.ones(18), 0, 0], opponents_0=np.tile(np.arange(32), (18, 1)))
        new, opp, rate = compact_split(known, split, scores, 0)
        self.assertGreater(rate, 0.)
        self.assertFalse(np.array_equal(split['opponents_0'], new['opponents_0']))
        self.assertTrue(np.all(opp < 36))
        for i, row in enumerate(opp):
            self.assertFalse(set(row).intersection(known[i][0]))
        scores[18:] += 99.
        scores[:, 36:] += 99.
        repeat = compact_split(known, split, scores, 0)
        np.testing.assert_array_equal(opp, repeat[1])

    def test_restore_row_alignment(self):
        full = np.array([[3., 1., 2.], [1., 2., 3.]])
        ids, cols = np.array([1, 0]), np.array([[2, 0], [1, 2]])
        target = restore_target(full, ids, cols)
        np.testing.assert_allclose(target, [[1., -1.], [-1., 1.]])
        with self.assertRaises(ValueError):
            restore_target(np.ones_like(full), ids, cols)

    def test_retention_and_control_are_separate(self):
        stats = {k: dict(ndcg=dict(ci=[.001], mean=.01), recall=dict(ci=[-.002]))
                 for k in ('Human', 'Wrong', 'Restore', 'Hybrid96', 'Token96', 'Token192')}
        self.assertTrue(gate(stats)['advance'])
        stats['Token192']['ndcg']['ci'][0] = -.003
        self.assertFalse(gate(stats)['advance'])
        self.assertTrue(gate(stats)['improved'])
        stats['Restore']['ndcg']['mean'] = .001
        self.assertFalse(gate(stats)['improved'])


if __name__ == '__main__':
    unittest.main()
