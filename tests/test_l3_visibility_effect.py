"""Direct token equality is not transitive document similarity."""

from itertools import combinations
from random import Random
import unittest

from l3_visibility import relations
from l3_visibility_effect import check_nested, effects, reconcile


def classes(keys, start):
    return {i + start: keys.index(x) + start for i, x in enumerate(keys) if keys.index(x) != i}


class Effect(unittest.TestCase):
    def test_nested_only_within_view(self):
        self.assertRaises(ValueError, check_nested, {4: 3}, {})
        check_nested({4: 3}, {3: 2, 4: 2})

    def test_both_directions(self):
        rows = {'A': {'p': 0, 'q': 2, 'r': 3}, 'B': {'q': 2, 'p': 3}}
        positions = dict(p=2, q=3, r=4)
        a, b = ({}, {3: 2}), ({4: 3}, {4: 3})
        z = effects(rows, positions, a, b, [0] * 5)
        self.assertEqual(z['unequal']['native_new'], dict(pairs=2, queries=2, groups=1))
        self.assertEqual(z['unequal']['both']['pairs'], 0)
        self.assertEqual(z['coarse']['native_only']['pairs'], 1)
        self.assertEqual(z['fine']['clipped_only']['pairs'], 1)
        self.assertEqual(z['fine']['clipped_prior']['pairs'], 1)
        self.assertEqual(z['fine']['clipped_new']['pairs'], 0)

    def test_pair_oracle(self):
        rng = Random(108)
        for _ in range(100):
            n = rng.randrange(3, 20)
            rows = {q: {i: rng.randrange(4) for i in range(n)} for q in range(3)}
            positions = {i: i + 3 for i in range(n)}
            roots = [0, 0, 2] + [0] * n
            full = [[rng.randrange(7) for _ in range(n)] for _ in range(2)]
            cut = [[x % 3 for x in row] for row in full]
            views = [(classes(f, 3), classes(c, 3)) for f, c in zip(full, cut)]
            got = effects(rows, positions, *views, roots)
            counts = [relations(rows, positions, group, roots) for view in views for group in view]
            reconcile(got, *counts)
            for name, test in [('native_new', lambda i, j: full[0][i] != full[0][j]),
                               ('native_only', lambda i, j: cut[1][i] != cut[1][j]),
                               ('both', lambda i, j: cut[1][i] == cut[1][j])]:
                pairs = [q for q, row in rows.items() for i, j in combinations(row, 2)
                         if row[i] != row[j] and cut[0][i] == cut[0][j] and test(i, j)]
                expected = dict(pairs=len(pairs), queries=len(set(pairs)), groups=len({roots[q] for q in pairs}))
                self.assertEqual(got['unequal'][name], expected)
            got['unequal']['both']['pairs'] += 1
            self.assertRaises(ValueError, reconcile, got, *counts)
