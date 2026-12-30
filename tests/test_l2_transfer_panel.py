"""Check exclusion of whole components and first-row selection."""

import unittest

from l2_transfer_panel import DOMAINS, select


class TransferPanelTest(unittest.TestCase):
    def test_drop_groups(self):
        comp = [j for j in range(0, 40, 2) for _ in range(2)]
        qs = [dict(subset=(*DOMAINS, 'fever')[(c // 2) % 3]) for c in comp]
        rows, counts = select(qs, [[i] for i in range(40)], comp, {0, 2}, size=6)
        self.assertEqual(counts, dict(nq=6, hotpotqa=6, fever=6))
        self.assertEqual(rows['ids'], rows['groups'])
        self.assertTrue(all(c % 2 == 0 and c > 2 for c in rows['ids']))
        self.assertEqual(rows['sources'], list(DOMAINS) * 6)
        self.assertEqual(rows['folds'], [i % 5 for i in range(6) for _ in DOMAINS])
        with self.assertRaisesRegex(ValueError, 'Panel too small'):
            select(qs, [[i] for i in range(40)], comp, {0, 2}, size=7)
