"""Directed balance on small complete, partial and aliased supervision graphs."""

from collections import Counter
from itertools import permutations, product
from math import fsum
import random
import unittest

import numpy as np

from l3_order_capacity import analyze, partitions, solve


class CapacityTest(unittest.TestCase):
    def test_triangle(self):
        # A>B, B>C, C>A with one extra B loser. Each question still has mass one.
        rows = [{'a': 3, 'b': 2, 'x': 2}, {'b': 3, 'c': 2}, {'c': 3, 'a': 2}]
        r = analyze(rows, [1] * 3, 'fine')
        self.assertEqual(r['direct']['pairs'], 0)
        self.assertEqual(r['longer']['questions'], 3)
        self.assertEqual(r['full']['weight'], 2.5)
        self.assertEqual(r['longer']['certificate']['primal'], 1.5)
        self.assertEqual(r['longer']['max_component'], 3)
        self.assertEqual(r['full']['outside']['total'], 0)
        for order in permutations(rows):
            self.assertEqual(r, analyze(order, [1] * 3, 'fine'))
        # Any fixed document shift cancels, even without a two-question reversal.
        offset = {'a': 7, 'b': 55, 'c': -1}
        flow, _ = solve({('a', 'b'): .5, ('b', 'c'): 1, ('c', 'a'): 1})
        self.assertEqual(fsum(t * (offset[a] - offset[b]) for (a, b), t in flow.items()), 0)

    def test_joint_and_disjoint(self):
        rows = [{'a': 3, 'b': 2}, {'b': 2, 'c': 0}, {'c': 3, 'a': 0},
                {'x': 3, 'y': 2}, {'y': 3, 'x': 2}, {'z': 1, 't': 0}]
        groups = [1, 1, 1, 2, 2, 3]
        self.assertEqual(analyze(rows, groups, 'coarse')['full']['arcs'], 0)
        r = analyze(rows, groups, 'joint')
        self.assertEqual(r['direct'], dict(mass=2, questions=2, groups=1, pairs=1))
        self.assertEqual(r['full']['groups'], 2)
        self.assertEqual(r['full']['outside_mass'], 2.)
        self.assertEqual(r['longer']['certificate']['primal'], 3.)
        self.assertFalse(r['full']['primary_candidate'])
        with self.assertRaises(ValueError):
            analyze(rows, range(6), 'joint')

    def test_dag_and_parallel(self):
        rows = [{'a': 3, 'b': 2, 'c': 0}, {'a': 2, 'c': 0}]
        self.assertEqual(analyze(rows, [1, 1], 'joint')['full']['pairs'], 0)
        rows += [{'c': 2, 'a': 0}]
        r = analyze(rows, [1] * 3, 'joint')
        self.assertEqual(r['direct']['mass'], 2.)
        self.assertEqual(r['longer']['pairs'], 0)
        self.assertAlmostEqual(r['full']['certificate']['primal'], 2 + 1 / 3)

    def test_exact(self):
        rng = random.Random(30010)
        for i in range(48):
            cap = {k: rng.randint(1, 2) for k in rng.sample(list(permutations(range(4), 2)), i % 8)}
            optimum = 0
            for values in product(*(range(z + 1) for z in cap.values())):
                net = Counter()
                for (a, b), x in zip(cap, values, strict=True):
                    net[a] += x
                    net[b] -= x
                if not any(net.values()):
                    optimum = max(optimum, sum(values))
            _, stats = solve(cap)
            self.assertAlmostEqual(stats['primal'], optimum)
            self.assertAlmostEqual(stats['dual'], optimum)
        for bad in (0., -1., np.inf, np.nan):
            with self.assertRaises(ValueError):
                solve({(1, 2): bad})

    def test_chain(self):
        comp = partitions([(i, i + 1) for i in range(3000)] + [(2019, 10)])
        self.assertEqual(comp[2019], comp[10])
        self.assertNotEqual(comp[2019], comp[2020])
        self.assertNotEqual(comp[9], comp[2019])


if __name__ == '__main__':
    unittest.main()
