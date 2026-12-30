"""Judged list swap arithmetic, conflict handling, shared-index interference."""

from collections import Counter
import unittest

import numpy as np
from scipy import sparse

from l11_metrics import cut
from l2_slot_swap import apply, combine, decision, propose, recall
from l2_slot_swap_run import replay


class SlotSwapTest(unittest.TestCase):
    @staticmethod
    def example():
        d = np.zeros((3, 100))
        d[:2, :95] = 2.
        d[0, 95] = 1.
        d[1, [95, 96]] = [.75, 2.]
        d[2, 0] = 1.
        return sparse.csr_matrix(d)

    def test_interference(self):
        q = np.zeros((2, 101))
        q[:, 95] = 1.
        full = sparse.hstack((self.example(), sparse.csr_matrix([[0.], [0.], [1.]])), format='csc')
        labels = [[(0, 1), (1, 4)], [(0, 4)]]
        data, report = replay(sparse.csr_matrix(q), full, labels, width=100)
        a = report['arms']['Oracle']
        self.assertEqual(a['accepted'], 1)
        self.assertEqual(a['spill_losses'], 1)
        self.assertEqual(a['isolated'], .5)
        self.assertEqual(report['paired']['Cut']['ndcg']['mean'], 0.)
        np.testing.assert_array_equal(data['visits'], [1, 1])
        self.assertFalse(report['summary']['advance'])

    def test_protected(self):
        d = self.example()
        thin = cut(d, 96)
        out = apply(d, thin, [(-.1, 95, 0, 1, 0)])
        self.assertEqual(out[1, 95], .75)
        self.assertEqual(out[0, 95], 0.)
        self.assertEqual(out.nnz, thin.nnz)
        d[0, 95] = 8.
        with self.assertRaises(ValueError):
            apply(d, cut(d, 96), [(-.1, 95, 0, 1, 0)])

    def test_wrong_or_tied(self):
        ids = np.arange(2)
        y = np.array([[0., 1.], [1., 0.]])
        stats = [Counter(), Counter()]
        options = {5: [(0, 1.)]}, {5: [(1, 2.)]}
        for a, b in ((1.5, 1.8), (1.5, 1.5)):
            proposal, _ = propose(np.array([a, b]), ids, y, options, stats, Counter())
            self.assertEqual(proposal[0] is not None, b <= a)
        self.assertEqual(stats[0]['flipped'], 1)
        self.assertEqual(stats[1]['flipped'], 0)

    def test_conflicts(self):
        a = [(-.1, 0, 2, 4, 0), (-.2, 0, 2, 6, 1), (-.2, 0, 5, 6, 2), (-.1, 1, 2, 4, 3)]
        self.assertEqual(combine(a), [a[1], a[3]])

    def test_boundary_ties(self):
        s = np.r_[np.ones(98) * 2., np.ones(10), np.zeros(3)]
        ids = np.array([1, 98, 101, 108])
        self.assertAlmostEqual(recall(s, ids, np.full(4, 2)), .35)
        self.assertEqual(recall(s, ids, np.ones(4)), 0.)
        self.assertEqual(recall(s[:105] * 0., ids[:2], np.full(2, 2)), 0.)

    def test_exact_against_independent_sort(self):
        rng = np.random.default_rng(993)
        for _ in range(16):
            row = rng.integers(0, 5, size=30).astype(float)
            row[[5, 16]] = [2., 1.]
            ids = np.array([5, 16, 1, 8, 12])
            labels = np.array([[0., 1.], [3., 1.], [2., 0.], [1., 1.], [2., 0.]])
            audit = Counter()
            options = {1: [(0, 0.)]}, {1: [(1, 4.)]}
            propose(row, ids, labels, options, [Counter(), Counter()], audit)
            self.assertEqual(audit['actions'], 1)

    def test_decision(self):
        a = np.zeros((16, 2))
        b = np.tile([.012, 0.], (16, 1))
        m = dict(Cut=a, Oracle=b, Permuted=a)
        s = dict(accepted=384, keys=128, effective=128., isolated=.014)
        self.assertTrue(decision(m, s)[1]['advance'])
        s['isolated'] = .016
        self.assertFalse(decision(m, s)[1]['advance'])
