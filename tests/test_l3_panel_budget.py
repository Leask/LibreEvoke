"""Check the design algebra independently of real query or judgment files."""

from fractions import Fraction as F
from itertools import product
from math import sqrt
from statistics import NormalDist
from unittest import TestCase

import l3_panel_budget as p


class Budget(TestCase):
    def test_extrema(self):
        for low, high in [(0, 4), (-4, 0), (-2, 2)]:
            for n in range(1, 6):
                values = {}
                for row in product(range(low, high + 1), repeat=n):
                    values.setdefault(sum(row), []).append(sum(x * x for x in row))
                for amount, sums in values.items():
                    a, b = p.squares(n, amount, low, high)
                    self.assertEqual(b, max(sums))
                    self.assertLessEqual(a, min(sums))
                    self.assertEqual(a, n * F(amount, n)**2)
                    if amount % n == 0:
                        self.assertEqual(a, min(sums))

    def test_rejections(self):
        for case in [(0, 1), (-2, 0), (True, 0), (2, 3), (1, -1)]:
            with self.assertRaises(ValueError):
                p.squares(*case, 0, 1)
        with self.assertRaises(ValueError):
            p.read(p.ROOT / 'l3-23-priority.json', p.PARENT)
        with self.assertRaises(ValueError):
            p.units(.03, .005, 0, .005)
        with self.assertRaises(ValueError):
            p.units(.03, -.002, -.002)

    def test_nine_cells(self):
        cells = {a + '_' + b: dict(n=0, net=[0, 0]) for a in p.LIMITS for b in p.LIMITS}
        cells['loss_tie'] = dict(n=2, net=[F(-1, 3), 0])
        cells['gain_gain'] = dict(n=1, net=[F(1, 6), F(1, 3)])
        low, high = p.dispersion(cells, 3, 0, F(-1, 6))
        self.assertEqual(low, F(1, 4) - F(1, 36))
        self.assertEqual(high, F(5, 12) - F(1, 36))
        self.assertEqual(p.dispersion(cells, 3, 1, F(1, 3)),
                         (F(2, 9), F(2, 9) + 2 * p.TIE**2 / 3))
        for n, mean in ((3, F(1, 6)), (4, F(-1, 6))):
            with self.assertRaises(ValueError):
                p.dispersion(cells, n, 0, mean)
        del cells['tie_tie']
        with self.assertRaises(ValueError):
            p.dispersion(cells, 3, 1, F(1, 3))

    def test_both_rank_constraints(self):
        normal = NormalDist()
        for effect in (.0055, .0075, .01):
            n = p.units(.02, effect, 0, .005)

            def probability(size):
                error = sqrt(.02 / size)
                cutoff = max(.005, normal.inv_cdf(.975) * error)
                return 1 - normal.cdf((cutoff - effect) / error)

            self.assertLess(probability(n - 1), .8)
            self.assertGreaterEqual(probability(n), .8)
        self.assertEqual(p.units(0, 0, -.002), 1)

    def test_balanced(self):
        a = dict(ndcg=(.01, .03), recall=(.01, .02))
        b = dict(ndcg=(.02, .04), recall=(.03, .06))
        x = p.panel([a, b])['per_domain']
        self.assertEqual(x['recall'], [p.units(v, 0, -.002) for v in (.01, .02)])
        self.assertEqual(x['rank'], [p.units(v, .0075, 0, .005) for v in (.0075, .0175)])
        self.assertEqual(p.panel([b, a]), p.panel([a, b]))

    def test_rare(self):
        for n in (1, 10, 261, 1249, 2048):
            row = p.rare(n)
            self.assertAlmostEqual((1 - row['upper_if_zero'])**n, .025)
            self.assertAlmostEqual(row['zero_at_boundary'], .998**n)
        self.assertGreater(p.rare(100)['zero_at_boundary'],
                           p.rare(2000)['zero_at_boundary'])
        with self.assertRaises(ValueError):
            p.rare(0)

    def test_replay(self):
        d = p.budget()
        k = d['minimum_zero']
        self.assertLessEqual(p.rare(k)['upper_if_zero'], .002)
        self.assertGreater(p.rare(k - 1)['upper_if_zero'], .002)
        for domain in d['sd'].values():
            for low, high in domain.values():
                self.assertTrue(0 < low <= high <= 1)
