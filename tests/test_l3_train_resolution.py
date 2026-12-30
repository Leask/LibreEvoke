"""Resolution controls using published sizes and invented effects only."""

from itertools import combinations
from math import log2
from unittest import TestCase

import numpy as np

import l3_train_resolution as r


class Resolution(TestCase):
    def test_sizes(self):
        g = r.geometry()
        self.assertEqual(g['singles'], 1811)
        self.assertEqual(g['singles'] + 2 * g['doubles'] + g['largest'], g['general'])

    def test_swaps_at_minimum_ideal(self):
        ideal = sum(g / log2(i + 2) for i, g in enumerate([3] * 3 + [2] * 3))
        for a, b, grade in r.SWAPS.values():
            value = r.swap(a, b, grade)
            difference = 1 / log2(a + 1) - (1 / log2(b + 1) if b <= 10 else 0)
            self.assertAlmostEqual(value['maximum'], (3 - grade) * difference / ideal)
            count = value['min_corrected']
            self.assertLess((count - 1) * value['maximum'], r.DEPTH * r.TARGET)
            self.assertGreaterEqual(count * value['maximum'], r.DEPTH * r.TARGET)
        self.assertFalse(r.swap(9, 10, 2)['feasible'])
        with self.assertRaisesRegex(ValueError, 'Swap'):
            r.swap(3, 1, 0)

    def test_all_unknown_placements(self):
        for n in (3, 5, 9):
            draws, _ = r.draws(n, 34023, 555)
            lo, hi = r.weight_envelope(draws, 11)
            for big in range(n):
                for a, b in combinations(set(range(n)) - {big}, 2):
                    size = np.ones(n)
                    size[big], size[a], size[b] = 11, 2, 2
                    w = 11 * draws[:, big] / (draws @ size)
                    q = np.quantile(w, .975)
                    self.assertLessEqual(lo[big], q)
                    self.assertLessEqual(q, hi[big])

    def test_integer_quantiles(self):
        rng = np.random.default_rng(34021)
        for n in (40, 41, 4096):
            data = rng.integers(-4, 5, (n, 19))
            data[:, 0] = 0
            data[:, 1] = -data[:, 2]
            np.testing.assert_allclose(r.sign_lower(data) / 40, np.quantile(data, .025, axis=0),
                                       atol=1.e-14)
        for zeros, expected in ((103, True), (104, False)):
            col = np.ones(4096)
            col[:zeros] = 0
            self.assertEqual(r.sign_lower(col) > 0, expected)

    def test_impossible_and_direction(self):
        counts, _ = r.draws(5, 34021, 40)
        u = np.full((5, 8), .15)
        self.assertFalse(r.simulate(counts, u, .001, .005)['possible'])
        self.assertEqual(r.simulate(counts, u, 1., 0.)['passes'], 0)
        self.assertEqual(r.simulate(counts, u, 1., .25)['passes'], 8)
