"""Adversarial checks for the fixed hypothesis TRAIN experiment."""

from itertools import permutations
import unittest

from l3_support_census import check, groups, select, signature, words


class BankTests(unittest.TestCase):
    def test_ambiguous_edges(self):
        rows = [('foo', 'bar', 0), ('foo', 'baz', 2), ('foo', 'bar', 1),
                ('foo', 'old', -1), ('foo', 'old', 0), ('foo', 'foo?', 0)]
        bank, summary = groups(rows)
        self.assertEqual(bank, {})
        self.assertEqual(summary['unknown'], 1)
        self.assertEqual(summary['conflict'], 1)
        self.assertEqual(summary['self_copy'], 1)
        with self.assertRaises(ValueError):
            check(rows, {(2, 'tf'): [('foo', 'bar', 'baz')]})

    def test_overlap_count_not_enough(self):
        q, a, b = map(words, ('cat and dog', 'a cat', 'a dog'))
        self.assertNotEqual(signature(q, a, 'tf'), signature(q, b, 'tf'))
        self.assertNotEqual(signature(q, a, 'tf'), signature(q, a + a, 'tf'))
        bank, _ = groups([('cat and dog', 'a cat', 0), ('cat and dog', 'a dog', 2)])
        self.assertEqual(select(bank, 2, 'tf'), (0, []))

    def test_strata(self):
        rows = [('foo', 'foo short', 0), ('foo', 'a foo long', 2)]
        bank, _ = groups(rows)
        self.assertEqual(select(bank, 2, 'length'), (0, []))
        self.assertEqual(select(bank, 2, 'tf'), (1, [('foo', 'foo short', 'a foo long')]))
        with self.assertRaises(ValueError):
            check(rows[:-1], {(2, 'tf'): select(bank, 2, 'tf')[1]})

    def test_irrespective_of_order(self):
        rows = [('chair', 'big', 0), ('chair', 'smaller', 2),
                ('BIG!', 'once', 0), ('BIG!', 'twice', 2)]
        expected = select(groups(rows)[0], 2, 'length')
        self.assertEqual(expected[0], 2)
        self.assertEqual(len(expected[1]), 1)
        for shuffled in permutations(rows):
            self.assertEqual(select(groups(shuffled)[0], 2, 'length'), expected)
        with self.assertRaises(ValueError):
            check(rows, {(2, 'length'): [('chair', 'big', 'smaller'),
                                         ('BIG!', 'once', 'twice')]})

    def test_bad_label(self):
        with self.assertRaises(ValueError):
            groups([('foo', 'bar', True)])
