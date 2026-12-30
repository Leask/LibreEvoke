"""Directional support without scores, cutpoint selection or new judgments."""

from collections import Counter
from fractions import Fraction
from itertools import product
import unittest

from l3_lex_work import work
from l3_term_witness import compare, costs, evidence, indicators, report, sign


def docs(*words):
    return {i: (Counter(s), len(s)) for i, s in enumerate(words)}


class WitnessTests(unittest.TestCase):
    def test_saturating_tf(self):
        def contribution(tf, length, b):
            return tf / (tf + 2 * (1 - b + b * length / 7)) if tf else 0

        for a, b in product(range(6), repeat=2):
            for la, lb in product(range(a, 9), range(b, 9)):
                tests = [contribution(a, la, x) > contribution(b, lb, x)
                         for x in (Fraction(0), Fraction(1, 4), Fraction(3, 4), Fraction(1))]
                mask = sign(a, b, la, lb)
                self.assertEqual(bool(mask & 1), a > 0 and b == 0)
                self.assertEqual(bool(mask & 2), all(tests))
                self.assertEqual(bool(mask & 4), any(tests))

    def test_fragile_alternative(self):
        d = docs('haaaaaaa', 'a')
        forward, reverse = evidence({'a', 'h'}, {'h'}, d[0], d[1])
        self.assertEqual(forward, [4, 7])
        self.assertEqual(reverse, [4, 0])
        m = indicators(*forward)
        self.assertEqual((m['binary_H'], m['robust_H'], m['possible_LH'], m['exclusive']),
                         (1, 1, 1, 0))

    def test_empty_and_absent(self):
        a, b = docs('xyz', '').values()
        self.assertEqual(evidence({'x'}, set(), a, b), ([7, 0], [0, 0]))
        self.assertEqual(evidence({'k'}, set(), a, b), ([0, 0], [0, 0]))

    def test_topic_macro_and_reversal(self):
        d = docs('h', 'g', 'i', 'g')
        cases = [({'h'}, {'g'}, {0: 3, 1: 2, 2: 2, 3: 1}), ({'h'}, {'g'}, {0: 2, 1: 3})]
        result = compare(cases, d, {'h', 'g'}, {3}, {2})
        self.assertEqual((result['n'], result['pairs']), (2, 3))
        self.assertEqual(result['forward']['exclusive']['real'], .5)
        self.assertEqual(result['reverse']['exclusive']['real'], .5)
        self.assertEqual(result['reverse']['exclusive']['placebo'], .25)
        self.assertEqual(result['forward']['exclusive']['real_n'], 1)

    def test_thresholds(self):
        d = docs('hh', 'a', 'b')
        cases = [({'h'}, {'a'}, {0: 3, 1: 2, 2: 0})]
        r = report(cases, d, Counter(h=10, a=5), 100)
        for name in ['coarse', 'fine']:
            self.assertTrue(r[name]['flag'])
            self.assertEqual(r[name]['50']['forward']['exclusive']['real'], 0)
        with self.assertRaisesRegex(ValueError, 'eligible'):
            compare([], d, set(), {2}, {0})

    def test_aggregate_reproduction(self):
        counts = Counter(x=9, y=50, z=10, p=99)
        for n in [1, 2, 19, 20, 21, 39, 40, 100, 2042]:
            keys = [set('xyzu'[:(i + 1) % 5]) for i in range(n)]
            rows = [(q, {'p'}, {}) for q in keys]
            self.assertEqual(costs(rows, counts, 100), work(keys, counts, 100))
