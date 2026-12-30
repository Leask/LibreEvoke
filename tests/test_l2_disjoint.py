"""TRAIN group separation for impact geometry fits."""

import unittest

from l2_disjoint import allocate
from l2_view_anchor import DOMAINS


class AllocationTest(unittest.TestCase):
    def test_disjoint(self):
        comp = [c for c in range(21) for _ in range(2)]
        queries = [dict(subset=DOMAINS[c % 3]) for c in comp]
        gold = [[c, c + 21] for c in comp]
        roles, counts = allocate(queries, gold, comp, {0, 1, 2}, n=5)
        self.assertEqual(counts, dict.fromkeys(DOMAINS, 6))
        self.assertEqual(len(set(roles['groups'])), 15)
        self.assertFalse(set(roles['groups']) & {0, 1, 2})
        self.assertTrue(all(i % 2 == 0 for i in roles['ids']))
        self.assertEqual(roles['gold'], [gold[i] for i in roles['ids']])
        self.assertEqual(roles['folds'], [i for i in range(5) for _ in DOMAINS])
        self.assertEqual(roles['sources'], list(DOMAINS) * 5)
        with self.assertRaisesRegex(ValueError, 'Insufficient groups'):
            allocate(queries, gold, comp, {0, 1, 2}, n=7)
