"""Offline count-only witness and independently enumerated rank permutations."""

from itertools import permutations, product
from math import fsum, log2
from statistics import mean
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from l3_query_rank_slots import change, describe, discounts, profile, reduce_with_slots
from l3_rank_trace import ABSENT, CENSORED, Item
from l3_supply import require
from l3_train_pairs import SEEDS
from l3_train_slots import witness
from test_l3_rank_trace import simple


def read(scores, labels):
    ids = list(range(len(labels)))
    row = simple(scores, ids, labels)
    return profile(row, tuple(zip(ids, labels, strict=True)))


def enumerate_slots(scores, grades):
    """Break ties by brute force, with unjudged distractors treated as positions."""
    levels = sorted(set(scores) - {0}, reverse=True)
    blocks = [list(permutations([i for i, x in enumerate(scores) if x == s])) for s in levels]
    ideal = fsum(g / log2(i + 2) for i, g in enumerate(sorted(grades, reverse=True)[:10]))
    rows = []
    for groups in product(*blocks):
        positions, gains, credit = [], [], 0.
        for r, i in enumerate(k for group in groups for k in group):
            w = 1. / ((ideal or 1.) * log2(r + 2)) if r < 10 else 0.
            if i < len(grades) and grades[i] >= 2:
                positions.append(w)
                gains.append(grades[i])
            elif i < len(grades):
                credit += grades[i] * w
        rows.append((gains, positions, credit))
    return rows


def crossed(a, b):
    return mean(fsum(g * w for g, w in zip(x, y, strict=True))
                for (x, _, _), (_, y, _) in product(a, b))


class SlotTests(TestCase):
    def test_fit_and_rank_modules_coexist(self):
        from l3_query_coefficient import request
        from l3_query_fit import Request
        from l3_query_slots import Request as Selection, request as select

        self.assertIs(request, select)
        self.assertIs(Request, Selection)
        self.assertIsNot(profile, select)

    def test_counts(self):
        result = witness()
        self.assertEqual(sum(result['frozen_histogram'].values()), 256)
        for bounds in result['per_seed']:
            for key in ('both-blind', 'noise-blind', 'both-noise'):
                self.assertLess(bounds[key][0], 0.)
                self.assertGreater(bounds[key][1], 0.)
        self.assertAlmostEqual(result['mean']['both-blind'][1], .002801129089682509)

    def test_all_strict_monotone_steps(self):
        grades = (3, 3, 2, 2, 0)
        pairs = [(i, j) for i in range(5) for j in range(5) if grades[i] > grades[j]]
        rates = []
        for rank in permutations(range(5)):
            wins = {(i, j) for i, j in pairs if rank[i] < rank[j]}
            score = fsum(g / log2(r + 2) for g, r in zip(grades, rank, strict=True))
            rates.append((wins, score))
        for (a, u), (b, v) in product(rates, repeat=2):
            if not a <= b:
                continue
            c = sum(j == 4 for i, j in b - a)
            f = len(b - a) - c
            lo = (2 * c + f) * (1 / log2(5) - 1 / log2(6))
            hi = (3 * c + f) * (1 - 1 / log2(3))
            self.assertLessEqual(lo - 1.e-12, v - u)
            self.assertLessEqual(v - u, hi + 1.e-12)

    def test_crosses_by_enumeration(self):
        rng = np.random.default_rng(173)
        for k in range(65):
            grades = [3, 2, 1, 3, 0]
            a, b = rng.integers(1, 5, size=(2, 6)).tolist()
            if k % 3 == 1:
                a[3] = b[3] = 0
            if k == 0:
                a, b = [1, 1, 1, 0, 0, 1], [3, 2, 1, 0, 0, 1]
            distractors = list(range(10, 22))
            for scores, high in ((a, k % 13), (b, (k + 4) % 13)):
                scores.extend(d if i < high else 1. / d for i, d in enumerate(distractors))
            x, y = read(a, grades), read(b, grades)
            pa, pb = enumerate_slots(a, grades), enumerate_slots(b, grades)
            aa, ab, ba, bb = [crossed(m, n) for m, n in product((pa, pb), repeat=2)]
            order = .5 * (ba - aa + bb - ab)
            slots = .5 * (ab - aa + bb - ba)
            weak = mean(e[2] for e in pb) - mean(e[2] for e in pa)
            total = bb - aa + weak

            def room(values):
                return mean(fsum((t - g) * w for t, g, w in
                                 zip(sorted(gs, reverse=True), gs, ws, strict=True))
                            for gs, ws, _ in values)

            expected = (order, slots, weak, total, room(pa), room(pb))
            np.testing.assert_allclose(change(x, y), expected, atol=1.e-13, rtol=0)

    def test_at_cutoff_and_massive_tie(self):
        m = 2303643
        self.assertAlmostEqual(sum(discounts(0, m, 3)),
                               3 / m * fsum(1 / log2(i + 2) for i in range(10)), places=17)
        weights = discounts(9, 3, 2)
        self.assertEqual(weights[1], 0.)
        self.assertAlmostEqual(weights[0], 2. / (3 * log2(11)))
        a = read([1, 1, 1] + list(range(3, 12)), [3, 2])
        b = read([2, 1, 1] + list(range(3, 12)), [3, 2])
        self.assertEqual(a.weight[1], 0.)
        self.assertGreater(change(a, b)[0], 0.)

    def test_isolation_and_censoring(self):
        a, b, c = [read(s, [3, 2, 0]) for s in ([1, 3, 2], [3, 1, 2], [3, 2, 1])]
        self.assertEqual(change(a, b)[1:3], (0., 0.))
        self.assertEqual(change(b, c)[0], 0.)
        self.assertAlmostEqual(a.room, change(a, b)[0])
        self.assertEqual(b.room, 0.)
        tail = [4.] * 1100
        u, v = [read(s + tail, [3, 2]) for s in ([1, 2], [2, 1])]
        self.assertNotEqual(u.gain, v.gain)
        self.assertEqual(change(u, v), (0.,) * 6)
        # One side is censored. The cross term still uses its judged order.
        w = read([6., 5.] + tail, [3, 2])
        self.assertGreater(change(u, w)[0], 0.)
        for labels in ([0, 0], [1, 1], [2, 2], [3, 3]):
            self.assertEqual(read([1., 1.], labels).room, 0.)
        self.assertEqual(read([0, 0, 1], [3, 2]).weight, ())

    def test_reject_drift(self):
        with self.assertRaisesRegex(ValueError, 'support'):
            change(read([1, 0], [3, 2]), read([0, 1], [3, 2]))
        x = Item(0, 3, (0, 1, *CENSORED))
        y = Item(1, 2, ABSENT)
        row = dict(eligible=140, trace=(x, y), ndcg10=0.)
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            profile(row, ((0, 3), (1, 2)))
        with self.assertRaisesRegex(ValueError, 'judgments'):
            profile(row, ((0, 2), (1, 3)))
        from test_l3_query_grading import Group
        group = Group('depth', 'synthetic', 'order', tuple(range(1249)), (), ())
        primary = dict(topics=1249, draws='x', seed=34021)
        for bad in ({'seeds': []}, {'draws': 'y'}):
            check = dict(primary, seeds=list(SEEDS))
            check.update(bad)
            with self.assertRaisesRegex(ValueError, 'Depth draw'):
                describe(group, [], primary, check, lambda: None)


def rehearsal():
    import test_l3_query_ledgers as old

    evidence = {}

    def augmented(*args):
        result, order, slots = reduce_with_slots(*args)
        ref = result['depth']['differences']['protected:both-blind']['ndcg10']
        fields = slots['contrasts']['both-blind']
        moved = order['contrasts']['both-blind']['moved']['mean']
        require(ref['mean'] > 0 and moved == fields['order']['mean'] == 0
                and abs(ref['mean'] - fields['positions']['mean']) < 1.e-11
                and fields['grade1']['mean'] == 0 and not evidence, 'Synthetic control')
        evidence.update(primary=ref, slots=slots, pairs_moved=moved)
        return result

    with patch.object(old.reader, 'reduce_ledgers', augmented):
        run = old.rehearsal(False)
    require(evidence and run['peak_bytes'] < 3 * 2 ** 30, 'Rehearsal memory')
    return dict(run, primary_unchanged=True, **evidence)


if __name__ == '__main__':
    import json

    print(json.dumps(rehearsal(), allow_nan=False, sort_keys=True))
