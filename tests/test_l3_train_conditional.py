"""Independent probability checks for the L3.14 archived loss analysis."""

from itertools import combinations, permutations
import math
import random
import unittest

from l3_train_conditional import (
    analyze, conditional, decompose, half_certificate, half_score, load, measure, origin,
)


def enumerate_pair(a, b, z):
    mass = tuple(math.exp(s) for s in (a, b, z))
    probabilities = {}
    for order in permutations(range(3)):
        probability = 1.
        for t, i in enumerate(order):
            probability *= mass[i] / sum(mass[k] for k in order[t:])
        probabilities[order] = probability
    ab = probabilities[0, 1, 2]
    both = ab + probabilities[1, 0, 2]
    return -math.log(ab), -math.log(both)


def human(scores):
    """Two 3s first, two 2s, then the explicit 0."""
    ordered, coarse = [], []
    for i, j in combinations(range(4), 2):
        full, common = enumerate_pair(scores[i], scores[j], scores[4])
        ordered.append(full if i < 2 <= j else common)
        coarse.append(common)
    return sum(ordered) / 6., sum(coarse) / 6.


def closed(scores):
    return sum(conditional(.5 * (a + b) - scores[4], a - b)
               for a in scores[:2] for b in scores[2:4]) / 4.


def independent(row):
    # Layout [3, 3, 2, 2, 0], true pairs (0,2) and (1,3).
    grid = []
    for i in (0, 2):
        for j in (1, 3):
            grid.append(human([row[k] for k in (i, j, 2 - i, 4 - j, 4)])[0])
    _, common = human(row)
    odds = []
    for a in row[:2]:
        for b in row[2:4]:
            left = enumerate_pair(a, b, row[4])[0]
            right = enumerate_pair(b, a, row[4])[0]
            odds.append(right - left)
    first = (grid[0] + grid[1]) / 2.
    second = (grid[0] + grid[2]) / 2.
    return (dict(coarse=common, first=first, second=second, matched=(first + second) / 2.,
                 blind=sum(grid) / 4., both=grid[0]), odds, grid[-1])


def check_origin():
    rng = random.Random(31402)

    def channel():
        scores = [rng.gauss(0., 1.) for _ in range(5)]
        scores = [x - sum(scores) / 5. for x in scores]
        scale = math.sqrt(sum(x * x for x in scores) / 5.)
        return [x / scale for x in scores]

    verified = 0
    for _ in range(256):
        row = [x + y for x, y in zip(channel(), channel(), strict=True)]
        starts, odds, reverse = independent(row)
        values = origin(starts)
        if not (math.isclose(values['mean_log_odds'], sum(odds) / 4., abs_tol=1.e-11)
                and math.isclose(values['reverse_full_loss'], reverse, abs_tol=1.e-11)
                and sum(x * x for x in odds) <= 80. + 1.e-11):
            raise ValueError('Origin identity')
        if 'scale_bracket' not in values:
            continue

        def cost(scale):
            return sum(math.log1p(math.exp(-scale * x)) for x in odds) / 4.

        # Golden section is not needed: derivative changes sign exactly once.
        lo, hi = 0., 1.
        for _ in range(60):
            mid = (lo + hi) / 2.
            if sum(x / (1. + math.exp(mid * x)) for x in odds) > 0.:
                lo = mid
            else:
                hi = mid
        lower, upper = values['scale_bracket']
        if not (lower <= hi <= upper
                and cost(lower) <= values['ce_at_low_upper'] + 1.e-11
                and cost(hi) <= cost(lower) + 1.e-11):
            raise ValueError('Scale bracket')
        verified += 1
    return verified


class Conditional(unittest.TestCase):
    def test_formula_and_bracket(self):
        self.assertGreater(check_origin(), 0)
        starts, _, _ = independent([1.] * 5)
        self.assertNotIn('scale_bracket', origin(starts))
        starts['matched'] += .02
        with self.assertRaisesRegex(ValueError, 'Unmatched'):
            origin(starts)

    def test_joint_order_and_half_certificate(self):
        rng = random.Random(31401)
        for _ in range(256):
            values = [rng.randrange(-60, 61) / 5. for _ in range(5)]
            value, common = human(values)
            self.assertAlmostEqual(1.5 * (value - common), closed(values), places=12)
            half = [half_score(x, values[-1]) for x in values]
            self.assertAlmostEqual(half[-1], values[-1])
            for i, j in combinations(range(5), 2):
                self.assertEqual(values[i] < values[j], half[i] < half[j])
                self.assertEqual(values[i] == values[j], half[i] == half[j])
            transformed, new_common = human(half)
            cost = 1.5 * (transformed - new_common)
            self.assertGreaterEqual(closed(values) - cost + 1.e-12,
                                    half_certificate(closed(values)))

    def test_pure_move_and_mixed_paths(self):
        plus = decompose((math.log(2.) / 2., math.log(2.)),
                         (math.log(2.) / 2. + math.log(10.), math.log(2.)))
        self.assertAlmostEqual(plus['start'], math.log(5. / 3.))
        self.assertAlmostEqual(plus['end'], math.log(32. / 21.))
        self.assertEqual(plus['gap_drop'], 0.)
        self.assertEqual(plus['logistic_drop'], 0.)
        self.assertGreater(plus['center_drop'], 0.)
        self.assertLess(decompose((1., -2.), (2., -2.))['center_drop'], 0.)
        for d in (-2., 0., 1.):
            self.assertEqual(decompose((2., d), (2., 3.))['center_drop'], 0.)
        left, right = (-1., .5), (1., -.25)
        a = decompose(left, right)
        b = decompose(right, left)
        for k in ('gap_drop', 'center_drop', 'logistic_drop'):
            self.assertAlmostEqual(a[k], -b[k])
        self.assertAlmostEqual(a['start'] - a['end'], a['gap_drop'] + a['center_drop'])

    def test_same_full_loss_and_all_wins_but_different_components(self):
        def scores(center, gap):
            return [center + gap / 2.] * 2 + [center - gap / 2.] * 2 + [0.]
        f, c = human(scores(2., 1.))
        lo, hi = 1.01, 8.
        self.assertGreater(human(scores(lo, 2.))[0], f)
        self.assertLess(human(scores(hi, 2.))[0], f)
        for _ in range(64):
            mid = .5 * (lo + hi)
            if human(scores(mid, 2.))[0] > f:
                lo = mid
            else:
                hi = mid
        g, b = human(scores(hi, 2.))
        self.assertAlmostEqual(g, f, places=13)
        self.assertGreater(abs(c - b), .02)

    def test_conditional_gain_can_hide_a_raw_margin_loss(self):
        shift = decompose((-3., 2.), (4., 1.))
        self.assertGreater(shift['start'], shift['end'])
        self.assertLess(shift['logistic_drop'], 0.)
        self.assertLess(shift['gap_drop'], 0.)

    def test_archive_and_incorrect_guard(self):
        record, audit = load()
        result = analyze(record, audit)
        self.assertEqual(len(result['heads']), 42)
        self.assertEqual(len(result['both_minus_control']), 12)
        for key, row in result['heads'].items():
            self.assertEqual('order' in row, key.endswith('-coarse'))
            if key.endswith('-both'):
                self.assertAlmostEqual(row['residual_drop'], 0.)
        broken = dict(record['fits']['31013-1-both'], protect=False)
        with self.assertRaisesRegex(ValueError, 'Both identity'):
            measure(broken, record['baseline'])

    def test_mismatches(self):
        for field in ('start', 'gain', 'rate', 'true_loss', 'seed'):
            record, audit = load()
            row = record['fits']['31019-0-blind']
            target = row['fine'] if field in ('gain', 'rate') else row
            target[field] += 1
            with self.assertRaises(ValueError):
                analyze(record, audit)
