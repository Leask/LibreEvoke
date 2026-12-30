"""Check full-input and 509-token alias readback with artificial tokens."""

import unittest
from unittest.mock import patch

from l3_visibility_scan import identify, readback


def fake(tok, texts, role, verify=False):
    if not verify or len(texts) > 16:
        raise ValueError('Witness')
    return [list(map(ord, t)) for t in texts], [list(map(ord, t[:768])) for t in texts]


@patch('l3_visibility_scan.dual', fake)
class Scan(unittest.TestCase):
    def setUp(self):
        text = 'a' * 800
        self.data = {11: text, 12: text + 'z', 13: 'x', 14: 'x', 15: text, 16: 'y'}
        self.role = 'document'

    def load(self, wanted):
        return ((i, self.data[i]) for i in sorted(wanted))

    def test_cut(self):
        groups, stats = identify(None, self.data.items(), self.role, 11, 6)
        self.assertEqual(groups['student'][0], {14: 13, 15: 11})
        self.assertEqual(groups['student'][1], {12: 11, 14: 13, 15: 11})
        self.assertEqual(groups['chars_then_student'][0], groups['student'][1])
        self.assertEqual(stats['changed'], {'raw': 3, 'limited': 0})
        result = readback(None, self.load, self.role, groups)
        self.assertEqual(result['rows'], 5)
        self.assertEqual(result['comparisons'], dict(student=[2, 3], chars_then_student=[3, 3]))

    def test_false_hit_and_missing(self):
        g, _ = identify(None, self.data.items(), self.role, 11, 6)
        self.data[15] += 'x'
        self.assertRaises(ValueError, readback, None, self.load, self.role, g)
        self.assertRaises(ValueError, readback, None, lambda ids: [], self.role, g)
        self.assertRaises(ValueError, identify, None, self.data.items(), self.role, 10, 6)
        self.assertRaises(ValueError, identify, None, self.data.items(), self.role, 11, 5)

    def test_unique(self):
        groups, _ = identify(None, enumerate(['a', 'b', 'c']), 'query', 0, 3)
        self.assertFalse(readback(None, lambda ids: self.fail(), 'query', groups)['rows'])

    def test_batch_boundary(self):
        rows = {i: str(i) for i in range(32)}
        rows[16] = rows[0]
        rows[31] = rows[15]
        g, _ = identify(None, rows.items(), 'query', 0, len(rows))
        self.assertEqual(readback(None, lambda ids: sorted((k, rows[k]) for k in ids), 'query', g)['rows'], 4)
        self.assertRaises(ValueError, readback, None, lambda ids: [(0, '0'), (0, '0')], 'query', g)
