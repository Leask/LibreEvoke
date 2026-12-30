"""Exhaustively verify the post-hoc in-sample order bound on tiny graphs."""

from collections import Counter
from fractions import Fraction
from itertools import permutations
import random
import unittest

from l3_order_check import discrete, minimum


def brute(weights, n):
    return min(sum((c for (a, b), c in weights.items() if order[a] > order[b]), Fraction(0))
               for order in permutations(range(n)))


class OrderCheck(unittest.TestCase):
    def test_fractional(self):
        rng = random.Random(914)
        for n in range(2, 7):
            options = list(permutations(range(n), 2))
            for _ in range(6):
                w = {k: Fraction(1, rng.randint(1, 51)) for k in rng.sample(options, n)}
                self.assertEqual(minimum(w), brute(w, n))
        with self.assertRaises(ValueError):
            minimum({(i, i + 1): 1 for i in range(10)})

    def test_complete(self):
        rng = random.Random(1120)
        for n in range(2, 7):
            for _ in range(3):
                rows = [[(v, rng.randrange(4)) for v in range(n)] for _ in range(6)]
                rows += [[(0, 3), (1, 2)], [(1, 3), (0, 0)]]
                for name, targets in [('fine', {(3, 2)}), ('coarse', {(2, 0), (3, 0)}),
                                      ('joint', {(3, 2), (2, 0), (3, 0)})]:
                    w = Counter()
                    for row in rows:
                        pairs = [(a, b) for a, h in row for b, l in row if (h, l) in targets]
                        for e in pairs:
                            w[e] += Fraction(1, len(pairs))
                    out = discrete(rows, [0] * len(rows), n, name)
                    self.assertEqual(Fraction(out['minimum']), brute(w, n))

    def test_transitive_and_mixed(self):
        rows = [[(0, 3), (1, 2), (2, 0)], [(2, 3), (0, 0)], [(3, 3), (4, 0)]]
        out = discrete(rows, [0, 0, 1], 7, 'joint')
        self.assertEqual(out['histogram'], {3: 1})
        self.assertEqual(out['minimum'], '2/3')
        self.assertEqual(out['extra'], 1. / 3.)
        plain = discrete(rows[:1], [0], 7, 'joint')
        self.assertEqual(plain['minimum'], '0')
        self.assertEqual(plain['histogram'], {})


if __name__ == '__main__':
    unittest.main()
