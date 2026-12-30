import itertools
import math
import unittest

from l3_direction_mass import balance, check, describe, weights


class MassTest(unittest.TestCase):
    def test_rows(self):
        for a, b, c in itertools.product(range(1, 6), repeat=3):
            grades = [0] * a + [1] * 2 + [2] * b + [3] * c
            row = weights(grades)
            check(grades, row)
            self.assertEqual(row, weights(grades[::-1]))
            self.assertAlmostEqual(row[3], 2 * b * c / ((b + c) * (b + c - 1) * (1 + a)))
            with self.assertRaises(ValueError):
                check(grades, (*row[:3], 0))

    def test_exhaustive_group_flips(self):
        groups = {0: [.3, .7, .4], 1: [1.7], 2: [.8]}
        result = balance(groups, 0)
        totals = [sum(v) for v in groups.values()]
        imbalances = [sum(x * y for x, y in zip(s, totals, strict=True)) / sum(totals)
                      for s in itertools.product([-1, 1], repeat=3)]
        self.assertAlmostEqual(result['rms'], math.sqrt(sum(z**2 for z in imbalances) / 8))
        self.assertAlmostEqual(result['giant'], totals[0] / sum(totals))
        self.assertGreater(result['rms'], result['naive_rms'])
        self.assertIsNone(balance({2: [1.]}, 2)['outside_rms'])

    def test_weighted_buckets(self):
        counts = [1, 2, 3, 4, 7, 8, 26]
        result = describe((i // 2, [0] * n + [1, 2, 3]) for i, n in enumerate(counts))
        self.assertEqual([x['count'] for x in result['zeros'].values()], [1, 2, 2, 2])
        self.assertEqual(result['mass']['tied']['quantiles'], [1 / 27, 1 / 5, 1 / 2])
        self.assertEqual(result['grade_one'], 7)
        self.assertEqual(result['pair_dilution'], 0)
        self.assertTrue(result['measure_scores'])
        self.assertTrue(result['avoid_single_sham'])
        self.assertEqual(result['groups']['squares'], 13)
        self.assertFalse(describe([(0, [0, 2, 3])])['measure_scores'])

    def test_fail_closed(self):
        for items in [[], [(1, [2, 3])], [(2, [0, 2, 2])], [(1, [0, 2, 3, 4])]]:
            with self.assertRaises(ValueError):
                describe(items)
