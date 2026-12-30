import unittest

import numpy as np

from l2_wordorder import assess, decisions, intervention, lexical, reverse


class WordOrder(unittest.TestCase):
    def test_reverse(self):
        qs = ['  a+b   c/d e   ', 'blue', 'cool\tcool', '100% Cotton', 'A/B a_b ~']
        rev = intervention(qs)
        self.assertEqual(rev[0], '  e   c/d a+b   ')
        self.assertEqual(rev[2], qs[2])
        self.assertEqual([reverse(q) for q in rev], qs)

    def test_invariant_bm25(self):
        q = ['a b b', 'c/c d']
        docs = ['a b', 'b', 'd', 'a']
        sizes = np.array([2, 2])
        self.assertTrue(np.array_equal(lexical(q, docs, sizes), lexical(intervention(q), docs, sizes)))

    def test_conjunction(self):
        values = dict(teacher=.95, teacher_rev=.92, english=.94, english_rev=.94,
                      multi=.90, multi_rev=.90, blank=.7, lexical=.80)
        rows = {k: np.full(12, v) for k, v in values.items()}
        self.assertTrue(decisions(rows)[0]['order_candidate'])
        rows['multi_rev'] -= .04
        self.assertFalse(decisions(rows)[0]['order_candidate'])
        rows['blank'] += .26
        self.assertFalse(decisions(rows)[0]['teacher_source'])

    def test_flat_kept(self):
        sizes = np.array([2, 2])
        z = np.array([2., 1., 3., 1.])
        names = ['teacher', 'teacher_rev', 'english', 'english_rev', 'multi', 'multi_rev', 'lexical', 'blank']
        stats = assess(dict.fromkeys(names, z), np.array([3, 0, 0, 0]), sizes, np.array([True, False]))
        self.assertEqual(stats['scores']['multi']['ndcg'], .5)
        self.assertEqual(stats['informative'], 1)
        self.assertEqual(stats['no_positive'], 1)
        self.assertEqual(stats['drift']['teacher']['changed'], 0)
