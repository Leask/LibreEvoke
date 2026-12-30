"""Isolation and accounting checks for the nested TRAIN policy."""

from hashlib import sha256
from itertools import permutations
from unittest import TestCase

import numpy as np

from l3_train_policy import (
    STEPS, aggregate, controls, direction, evaluate, held_policy,
    partition, prefix, prepare, shuffled, unit,
)


def fixture():
    rng = np.random.default_rng(120)
    n, k, d = 32, 12, 5
    w = rng.uniform(1, 2, (n, k))
    h, e = unit(rng.normal(size=(2, n, k, d)))
    docs = rng.normal(size=(n, 5, k))
    lex = rng.uniform(size=(n, 5))
    signs = rng.choice([-1, 1], size=(n, 2))
    return w, h, e, docs, lex, signs


class Policy(TestCase):
    def test_parse_only_pinned_rows(self):
        raw = '[[1,2],[3,4],unparseable]'
        pin = sha256(b'[[1,2],[3,4]]').hexdigest()
        self.assertEqual(prefix(raw, 2, pin), [[1, 2], [3, 4]])
        with self.assertRaises(ValueError):
            prefix(raw, 1, pin)

    def test_constant_column_ignored_for_shifted_queries(self):
        x = np.linspace(0., 1., 31)[:, None]
        y = np.column_stack((x, x * 0, -x))
        mixed = np.column_stack((x, np.full(len(x), .1)))
        target = np.column_stack((x, np.full(len(x), 1e20)))
        np.testing.assert_array_equal(controls(mixed, y, target), controls(x, y, x))

    def test_equal_tv_and_support(self):
        w = fixture()[0]
        p = w / w.sum(1)[:, None]
        move = direction(p, np.round(w, 1))
        for step in STEPS:
            actual = p + move * step
            np.testing.assert_allclose(actual.sum(1), 1)
            np.testing.assert_allclose(abs(actual - p).sum(1) / 2, step)
            self.assertGreaterEqual((actual / p).min(), .5 - 1e-12)
            self.assertLessEqual((actual / p).max(), 2 + 1e-12)
        with self.assertRaises(ValueError):
            direction(p, np.ones_like(p))
        with self.assertRaises(ValueError):
            direction(np.ones((2, 4)) / 4, w[:2, :4])

    def test_outer_slate_does_not_change_action(self):
        raw = fixture()
        folds = np.split(np.arange(32), 4)
        initial = held_policy(prepare(*raw), folds, 1)
        for x in raw[3:]:
            x[folds[1]] *= -1
        raw[3][folds[1], 0] += 1000.
        raw[4][folds[1], 1] -= 1000.
        edited = held_policy(prepare(*raw), folds, 1)
        for lhs, rhs in zip(initial, edited, strict=True):
            np.testing.assert_array_equal(lhs, rhs)

    def test_exact_permutation(self):
        vals = np.random.default_rng(120).normal(size=(4, 4, 8))
        pick = np.array([2, 1, 1, 0])
        all_rows = [vals[np.arange(4), list(perm)] for perm in permutations(pick)]
        np.testing.assert_allclose(shuffled(vals, pick), np.mean(all_rows, axis=0))
        costs = np.broadcast_to(STEPS[None, :, None], (4, 4, 1))
        self.assertAlmostEqual(shuffled(costs, pick).sum(), STEPS[pick].sum())

    def test_constant_design_and_noop(self):
        x = np.ones((8, 3))
        for gains, expected in (([0., 0., -.1], 0), ([0., .1, .1], 2)):
            pick = controls(x, np.tile(gains, (8, 1)), x[:3])
            np.testing.assert_array_equal(pick, expected)

    def test_manual_counterfactual(self):
        raw = fixture()
        data = prepare(*raw)
        w, _, _, docs, lex, signs = raw
        ids = np.arange(len(w))
        p = w / w.sum(1)[:, None]
        actual = evaluate(data, ids, w, .43)
        for i, b in enumerate(STEPS):
            after = w + b * direction(p, w) * w.sum(1)[:, None]
            scores = np.einsum('ndk,nk->nd', docs, after) + .43 * lex
            for j, (a, c) in enumerate(signs):
                pos = [0 if a > 0 else 1, 2 if c > 0 else 3]
                neg = [1 - pos[0], 5 - pos[1]]
                wins = [scores[j, u] > scores[j, v] for u in pos for v in neg]
                wins.extend(scores[j, :4] > scores[j, 4])
                np.testing.assert_array_equal(actual[j, i], wins)

    def test_repetition_is_not_more_cases(self):
        parts = [partition(prepare(*fixture()), 31011)]
        tab = aggregate(parts)
        self.assertEqual(tab['arms'], aggregate(parts * 3)['arms'])
        meta = tab['partitions'][0]
        fields = ('upside', 'flat', 'downside_only', 'offset')
        self.assertEqual(sum(meta[k] for k in fields), 32)
        self.assertEqual(sum(meta['count']), 32)
        oracle = sum(tab['arms']['oracle']['net'])
        self.assertGreaterEqual(oracle, sum(tab['arms']['policy']['net']))
