"""Contexts are endpoint-disjoint; all documents and bridge queries matter."""

from collections import Counter
from functools import lru_cache
from itertools import product
import unittest

from l3_contexts import Survey, components, counts, independent, panels


def packed(roles, fixed):
    """Exhaustive endpoint masks, not a formula using role counts."""
    lists = [tuple(range(begin, begin + n)) for begin, n in zip((0, 8, 16), roles)]
    choices = set()
    for group in product(*lists):
        if fixed is not None and group[fixed] != lists[fixed][0]:
            continue
        choices.add(sum(1 << v for i, v in enumerate(group) if i != fixed))

    @lru_cache(None)
    def search(busy):
        return max((1 + search(busy | bits) for bits in choices if not busy & bits), default=0)

    return search(0)


class Contexts(unittest.TestCase):
    def test_disjoint_capacity(self):
        for a, b, c in product(range(4), repeat=3):
            row = [(i, g) for i, g in enumerate([3] * a + [2] * b + [0] * c)]
            hist = counts(row)[1]
            result = Counter({(k, kind): n for k, kind, n in panels(hist)})
            for name, roles in [('fine', (a, b)), ('strict', (a, c)),
                                ('coarse', (a + b, c)), ('triple', (a, b, c))]:
                self.assertEqual(packed(roles, None), result[name, 'disjoint'])
                self.assertEqual(independent(row)[name], result[name, 'disjoint'])
                self.assertEqual(packed(roles, 0), result[name, 'fixed_high'])
                if len(roles) == 2:
                    self.assertEqual(packed(roles, 1), result[name, 'fixed_low'])

    def test_bridge_and_mixed_grade(self):
        links = components(6, [(5, 1), (4, 0), (5, 4), (4, 2)])
        self.assertEqual(links, {0: 0, 1: 0, 2: 0, 4: 0, 5: 0})
        row = [(links.get(i, i), g) for i, g in enumerate([3, 3, 1, 2])]
        self.assertEqual(counts(row), ([0, 1, 1, 2], [0, 0, 1, 0], 1))
        self.assertEqual(counts(row[::-1]), counts(row))
        self.assertEqual(counts(row[:2])[1], [0, 0, 0, 1])

    def test_anchor_and_population(self):
        survey = Survey(Counter([10, 10, 15, 18]))
        shared = [(i, int(i == 0) + 2) for i in range(6)]
        survey.add(10, shared)
        survey.add(10, [(4, 1)])  # Not eligible but still rules out sole membership.
        for group in (15, 18):
            survey.add(group, [(i, 2 + i % 2) for i in range(12)])
        view = survey.finish(1)['views']['family']['fine']
        self.assertEqual(view['fixed_high']['levels'][-1]['topics'], 3)
        self.assertEqual(view['disjoint']['levels'][-1]['topics'], 2)
        self.assertEqual(view['disjoint']['total'], 13)
        self.assertEqual(view['disjoint']['levels'][0],
                         dict(required=1, topics=3, groups=3, sole=2,
                              group_floor=2, sole_floor=1, largest=1))

    def test_concentration_and_zero(self):
        survey = Survey(Counter({0: 3}))
        for i in range(3):
            survey.add(0, [(i, 3), (i + 1, 0)])
        views = survey.finish(2424)['views']['family']
        self.assertEqual(views['fine']['disjoint']['total'], 0)
        first = views['strict']['disjoint']['levels'][0]
        self.assertEqual((first['largest'], first['groups'], first['group_floor']), (3, 1, 0))

    def test_invalid(self):
        for edges in ([(1, 1)], [(1, 2)], [(3, 0)], [(0, -1)]):
            with self.assertRaises(ValueError):
                components(3, edges)
        with self.assertRaises(ValueError):
            counts([(0, 4)])
        with self.assertRaises(ValueError):
            Survey(Counter([3])).finish(1)
