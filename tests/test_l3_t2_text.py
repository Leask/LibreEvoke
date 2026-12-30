"""Tests for direct answer collisions vs transitive evaluation dependence."""

import io
import unittest
from unittest.mock import patch

from l3_t2_text import analyze, inventory, stream


class InputTests(unittest.TestCase):
    def test_identity(self):
        rows = ['pid\ttext\n', '1\t  Ａ\n', '2\ta\n', '3\tb\tc\n', '4\t \n']
        docs, meta = inventory(rows, 4)
        self.assertEqual(docs['1'], docs['2'])
        self.assertEqual(meta['full'], dict(keys=2, repeated=1, largest=2, excess=1))
        self.assertEqual((meta['extra_tabs'], meta['empty']), (1, 1))
        self.assertEqual(inventory(rows[1:], 4)[0], docs)

    def test_stop_on_malformed(self):
        for rows in [['pid\tunknown'], ['1\tA', '1\tA'], ['3'], [' a\tb']]:
            with self.assertRaises(ValueError):
                inventory(rows, len(rows))
        with self.assertRaises(ValueError):
            inventory(['pid\tpassage', '1\tx'], 2)

    def test_length_and_digest(self):
        with patch('l3_t2_text.LENGTH', 3):
            for blob in (b'bad', b'toobig', b''):
                with self.assertRaises(ValueError):
                    stream(io.BytesIO(blob))

    def test_teacher_ambiguity(self):
        a = '字' * 768
        docs, meta = inventory(['1\t' + a, '2\t' + a + 'A', '3\tother'], 3)
        self.assertEqual((meta['clipped'], meta['prefix']['excess']), (1, 1))
        stats = analyze({7: {'1': 2, '2': 3, '3': 0}}, docs)
        self.assertEqual(stats['collisions']['full']['mixed'], 0)
        self.assertEqual(stats['collisions']['prefix']['fine'], 1)
        self.assertEqual(stats['collisions']['prefix']['primary'], 0)
        self.assertEqual((stats['clean_triple'], stats['triple']), (0, 1))

    def test_bridge_not_contradiction(self):
        a = 'x' * 768
        docs = {'1': ('A', 'A'), '2': ('a', 'a'), '3': ('B', 'B'),
                '4': ('B', 'B'), '5': (a + '1', a), '6': (a + '2', a)}
        rows = {1: {'1': 2, '2': 0}, 2: {'3': 2, '5': 0}, 3: {'4': 3, '2': 3},
                4: {'6': 3, '1': 0}}
        stats = analyze(rows, docs)
        self.assertEqual(stats['clean_primary'], 3)
        self.assertEqual([v['primary']['groups'] for v in stats['graph'].values()], [2, 1, 1])
        self.assertEqual(stats['collisions']['affected'], 0)

    def test_missing_not_an_unjudged_negative(self):
        with self.assertRaises(ValueError):
            analyze({1: {'1': 2}}, {})
        docs = {'1': (None, None), '2': ('a', 'a')}
        stats = analyze({1: {'1': 0, '2': 3}}, docs)
        self.assertEqual(stats['collisions']['empty_topics'], 1)
        self.assertEqual(stats['clean_primary'], 0)

    def test_direct_same_text_mixed(self):
        docs = {'1': ('A', 'A'), '2': ('A', 'A'), '3': ('C', 'C')}
        stats = analyze({1: {'1': 0, '2': 2}, 2: {'1': 0, '2': 0, '3': 2}}, docs)
        self.assertEqual(stats['collisions']['full']['primary'], 1)
        self.assertEqual(stats['clean_primary'], 1)
        self.assertFalse(stats['ready_for_overlap'])


if __name__ == '__main__':
    unittest.main()
