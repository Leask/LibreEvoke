"""Pairs must be distinct, aligned and component-disjoint."""

import unittest

from l2_evidence_supply import components
from l2_views import ordered_pairs


class TestViews(unittest.TestCase):
    def test_order(self):
        labels = [[0], [0], [1], [1], [1, 2], [2], [2], [3], [4], [4]]
        rows = [dict(query=s, subset='one') for s in ('a', 'A', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i')]
        docs = {0: 'same', 1: 'same', 2: 'other', 3: 'alone', 4: 'more'}
        comp = components(rows, labels, docs)
        r = ordered_pairs(rows, labels, docs, comp, panel=1)
        self.assertEqual(r['ids'], [0, 2, 8, 9, 7])
        self.assertEqual(r['paired'], 4)
        self.assertEqual(r['folds'], [0, 0, 1, 1, 0])
        self.assertEqual(r['gold'][:2], [[0], [1]])
        self.assertEqual(r['groups'][0], r['groups'][1])
        self.assertEqual(len(set(r['groups'])), 3)
        with self.assertRaisesRegex(ValueError, 'Short panel'):
            ordered_pairs(rows, labels, docs, comp, panel=2)
        rows[4]['subset'] = 'two'
        with self.assertRaisesRegex(ValueError, 'Cross-source'):
            ordered_pairs(rows, labels, docs, comp, panel=1)

    def test_distinct_meaning_not_assumed(self):
        rows = [dict(query=s, subset='one') for s in ('x', 'X', 'y', 'z')]
        docs = {0: 'same', 1: 'other'}
        labels = [[0], [0], [0, 1], [1]]
        comp = components(rows, labels, docs)
        r = ordered_pairs(rows, labels, docs, comp, panel=1)
        self.assertEqual(r['paired'], 0)
        self.assertEqual(r['ids'], [0])
