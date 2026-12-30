"""No host data needed for the evidence census."""

import unittest

from l2_evidence_supply import audit, components, decision, norm


class EvidenceTest(unittest.TestCase):
    def test_aliases_and_links(self):
        q = [dict(query=x, subset=s) for x, s in
             [('A', 'en'), (' a ', 'en'), ('b', 'fr'), ('c', 'en'), ('d', 'fr'), ('f', 'fr')]]
        pos = [[0], [1], [0], [2, 3], [3], [4]]
        doc = dict(enumerate(map(norm, ['a', 'A', 'a', 'x', 't'])))
        comp = components(q, pos, doc)
        self.assertEqual(comp, [0, 0, 0, 0, 0, 5])
        report = audit(q, pos, doc, comp)
        self.assertEqual(report['sole'], dict(texts=1, components=1, distinct_links=2))
        self.assertEqual(report['repeated']['texts'], 2)
        self.assertEqual(report['multiple'], 1)
        self.assertEqual(audit(q, pos, doc, comp, 'en')['sole']['texts'], 0)
        with self.assertRaisesRegex(ValueError, 'Missing evidence'):
            components(q, pos, {0: 'x'})

    def test_minimum(self):
        def supply(n):
            return dict(sole=dict(components=n))

        src = dict(a=supply(64), b=supply(64))
        self.assertFalse(decision(supply(255), src))
        self.assertTrue(decision(supply(256), src))
        src['b'] = supply(63)
        self.assertFalse(decision(supply(256), src))
