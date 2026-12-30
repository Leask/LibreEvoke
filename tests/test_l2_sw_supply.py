"""No data, model or network access."""

import unittest

from l2_sw_supply import inventory, split


class ArticleTest(unittest.TestCase):
    def test_purge_without_grades(self):
        topics = {str(i): f'Question {i}?' for i in range(10)}
        topics['10'] = '  question 0?  '
        sets = split(topics, {}, {})['sets']
        self.assertTrue(any('10' in v and '0' in v for v in sets.values()))
        fit, other = sets['fit'][0], sets['unused'][0]
        docs = {'0#2': ('word', 'evidence'), '0#3': ('A', 'B'), '1#1': ('WORD', 'C'),
                '2#0': ('', ' Evidence '), '3#0': ('', 'D')}
        y = {fit: dict.fromkeys(docs, 1), other: {'0#2': 0}}
        roles = split(topics, docs, y)
        self.assertEqual(roles['keep'][fit], ['3#0'])
        y[other]['0#2'] = 1
        self.assertEqual(split(topics, docs, y), roles)

    def test_outside_all_positive_articles(self):
        labels = {'a': {'1#0': 1, '2#0': 1, '1#1': 0, '3#0': 0}, 'b': {'4#0': 0, '5#0': 1}}
        roles = dict(groups=dict(readout=340), keep={'a': list(labels['a']), 'b': ['4#0']})
        stats = inventory(roles, labels)
        self.assertEqual(stats['lost'], 1)
        self.assertEqual(stats['pairs'], 4)
        self.assertEqual(stats['outside_pairs'], 2)
        self.assertEqual(stats['outside'], 1)
        self.assertFalse(stats['ready'])
