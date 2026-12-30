"""Administrative shortcut checks on invented orders, without data files."""

from itertools import permutations
import unittest
from unittest.mock import patch

import l3_blind_order as audit


class OrderTest(unittest.TestCase):
    def test_enumeration(self):
        for h in range(1, 4):
            for l in range(1, 4):
                for order in permutations(range(h + l)):
                    a, b = order[:h], order[h:]
                    self.assertEqual(audit.tally(a, b), audit.brute(a, b))

    def test_independent_endpoints(self):
        self.assertEqual(audit.tally([0, 3], [1, 2]), (2, 4, 0, 4))
        self.assertEqual(audit.tally([0], [1, 2]), (2, 2, 0, 0))
        with self.assertRaises(ValueError):
            audit.tally([0, 1], [1, 2])

    def test_balanced_leak_and_tie_break(self):
        up = audit.tally([0, 1], [2, 3])
        down = audit.tally([2, 3], [0, 1])
        out = audit.summarize([(8, [up] * 3), (2, [down] * 3)], True)
        self.assertEqual(out['all']['judgment'], {'first': .5, 'same': 1})
        self.assertEqual(out['without_largest']['numeric']['first'], 1)
        with self.assertRaises(ValueError):
            audit.summarize([(2, [up] * 3)], True)

    @patch.object(audit, 'PREFIX', (1, 2))
    def test_within_topic_weights_and_rule_order(self):
        rows = {'q1': {'10': 3, '2': 2}, 'q2': {'2': 2, '3': 2, '10': 3, '11': 3},
                'q3': {'10': 3, '11': 3, '2': 2, '3': 2}}
        positions = {'10': 0, '11': 1, '3': 2, '2': 3}
        out = audit.measure(rows, [0, 1, 2], positions, False, lambda: None)
        s = out['single']['all']
        self.assertEqual(s['pairs'], 9)
        self.assertEqual(s['judgment']['first'], 2 / 3)
        self.assertEqual(s['numeric']['first'], 0)
        self.assertEqual(s['collection']['first'], 1)
        self.assertEqual(out['double']['all']['judgment'], {'first': .5, 'same': 1})
        self.assertEqual(out['exact_checks']['double2'], {'pairs': 8, 'disjoint': 8})
