import unittest

from l13_data import group
from l2_supply import audit, eligible, families, order, pack
from l2_supply_run import metadata


class Inventory(unittest.TestCase):
    def test_query_quarantine(self):
        records = [
            ('us', 'train', 0, 1, 'Red Hat', 'a'),
            ('us', 'test', 0, 2, 'hat RED', 'b'),
            ('us', 'train', 1, 3, 'shoe', 'c'),
            ('jp', 'train', 0, 4, 'watch', 'd'),
            ('us', 'train', 0, 5, 'bank', 'e'),
            ('us', 'train', 0, 6, 'unique', 'f'),
            ('us', 'train', 0, 7, 'one', 'g'),
            ('us', 'train', 0, 7, 'two', 'h'),
        ]
        keys, _, blocked, _ = eligible(records, group, {5}, {'x'})
        self.assertEqual(set(keys), {6})
        self.assertEqual(blocked, set('abcdexgh'))

    def test_foreign_mixed_and_empty(self):
        items = [('us', p, p, '') for p in 'abcdef']
        items += [('es', 'a', 'z', ''), ('us', 'g', None, '')]
        use, _ = families(items, {'d'}, lambda t, c: [0, 0, 2, 3, 3, 5, 6, 2], bool, 8, 5)
        self.assertEqual(use, {'f': 5})

    def test_unused_short_list_and_cap(self):
        a, b, c, d = sorted(range(4), key=order)
        keys = {a: 'a', b: 'b', c: 'b', d: 'd'}
        pairs = {a: set(range(8)), b: set(range(9)), c: set(range(50)), d: set(range(9, 59))}
        family = dict(enumerate(range(59)))
        family[0] = 1
        rows, summary = pack(keys, pairs, family)
        self.assertEqual(rows, pack(dict(reversed(list(keys.items()))), pairs, family)[0])
        self.assertEqual([r[0] for r in rows], [b, d])
        self.assertEqual(summary['pairs'], 40)
        self.assertEqual(summary['short'], 1)
        self.assertEqual(summary['duplicate'], 1)
        with self.assertRaises(ValueError):
            audit(rows + rows, keys, pairs, family)

    def test_no_partial_reuse(self):
        keys = {1: 'a', 2: 'b'}
        rows, summary = pack(keys, {1: set(range(9)), 2: set(range(9))}, dict(enumerate(range(9))))
        self.assertEqual(len(rows), 1)
        self.assertEqual(summary['depleted'], 1)

    def test_no_grades(self):
        with self.assertRaisesRegex(ValueError, 'Forbidden'):
            list(metadata('examples', ['esci_label']))
