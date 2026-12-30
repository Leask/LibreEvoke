"""Check a grade-blind split, document purging, and preference counts."""

import unittest

from l2_antique import inventory, split


class AntiqueTest(unittest.TestCase):
    def test_split(self):
        qs = {str(i): f'question {i}?' for i in range(10)}
        qs['11'] = '  QUESTION 0? '
        initial = split(qs, {}, [])
        sets = initial['sets']
        self.assertEqual(initial['groups'], dict(fit=6, readout=2, unused=2))
        self.assertTrue(any('0' in v and '11' in v for v in sets.values()))
        a, b = sets['fit'][0], sets['unused'][0]
        docs = {'66_1': 'A', '66_2': 'B', '62_1': '   b ', b + '_1': 'C', a + '_0': 'D'}
        links = [(a, k) for k in docs] + [(b, '66_2')]
        actual = split(qs, docs, links)
        self.assertEqual(actual['sets'], sets)
        self.assertEqual(actual['keep'], {a: [a + '_0']})

    def test_counts(self):
        roles = dict(sets=dict(fit=['1', '2']), groups=dict(readout=400),
                     keep={'1': ['1_0', '1_1', '3_2'], '2': ['2_1']})
        rows = [('1', '1_0', 'U0', 4), ('1', '1_1', 'Q0', 2), ('1', '3_2', 'E0', 3),
                ('2', '2_1', 'Q0', 4), ('2', '2_0', 'Q0', 1), ('3', '3_0', 'Q0', 1)]
        out = inventory(roles, rows)
        self.assertNotIn('Q0:1', out['origins'])
        self.assertEqual(out['summary']['strict_pairs'], 3)
        self.assertEqual(out['summary']['binary'], 1)
        self.assertEqual(out['summary']['own'], 1)
        self.assertEqual(out['summary']['other'], 1)
        self.assertFalse(out['summary']['ready'])
