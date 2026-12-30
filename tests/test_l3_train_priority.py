"""Independent checks for fixed direction accounting and local swaps."""

from itertools import combinations
from unittest import TestCase

import numpy as np

from l3_train_audit import accuracy
from l3_train_policy import (
    SEEDS, STEPS, aggregate, evaluate, held_policy, partition, prepare,
)
from l3_train_priority import (
    BUDGET, audit_one, classify, combine, inspect_rows, moves, replay, study,
)
from l3_train_shells import LABELS, ledger
from test_l3_train_policy import fixture


def trial():
    # One ordinary gain and a loss split between shells by a boundary tie.
    step = STEPS[:, None]
    after = np.sign(np.array([-.08, .125]) + step * [1., -1.])
    change = (after - after[0]) / 2
    arms, contrasts = {}, {}
    for name, delta in zip(LABELS, change, strict=True):
        arms[name] = dict(gained=delta.clip(0), harmed=(-delta).clip(0), net=delta)
        contrasts[name] = dict(by_seed=[(2 - delta.sum()) / 2048] * 3)
    return dict(arms=arms, contrasts=contrasts)


def manual(w, scores):
    """Integrate from opposite ends without using cumulative interval code."""
    order = sorted(range(len(w)), key=scores.__getitem__)
    rows = []
    for a, b in [(0, 0), *combinations(range(len(w)), 2)]:
        seq = [a if i == b else b if i == a else i for i in order]
        row = np.zeros_like(w)
        for indices, rate in ((seq, -2), (seq[::-1], 4)):
            remaining = sum(w) / abs(rate)
            for i in indices:
                mass = min(remaining, w[i])
                row[i] += mass * rate * BUDGET
                remaining -= mass
        rows.append(row)
    return np.stack(rows)


class Ledger(TestCase):
    def test_endpoint_and_integrated_bounds(self):
        result = ledger(trial())
        rows = result['shells']
        self.assertEqual(rows[1]['gained'], [3, 0])
        self.assertEqual(rows[1]['harmed'], [0, 1.5])
        self.assertEqual(rows[2]['harmed'], [0, 1.5])
        for r in rows:
            lo, hi = r['mean_uniform_from_zero']
            true = max(0., min(r['end'], .125) - .08) / r['end']
            self.assertLessEqual(lo, true)
            self.assertGreaterEqual(hi, true)

    def test_changing_fixed_ray_rejected(self):
        result = trial()
        result['arms']['large'] = result['arms']['noop']
        with self.assertRaises(ValueError):
            ledger(result)

    def test_partition_disagreement_rejected(self):
        result = trial()
        result['contrasts']['large']['by_seed'][2] += 1 / 2048
        with self.assertRaises(ValueError):
            ledger(result)


class Priority(TestCase):
    def test_unequal_mass_exact_against_manual_with_priority_ties(self):
        w = np.array([19., 14., 21., 17., 10., 19.])
        scores = np.array([0., 1., 1., 3., 4., 5.])
        actual = moves(w, scores)
        np.testing.assert_allclose(actual, manual(w, scores), atol=1e-12)
        # The swap of ranks 0 and 4 changes an intermediate donor.
        self.assertNotAlmostEqual(actual[0, 2], actual[4, 2])
        np.testing.assert_allclose(abs(actual).sum(1), 2 * BUDGET * w.sum())
        self.assertTrue((w + actual > 0).all())

    def test_invalid_and_nonfinite_input(self):
        for bad in (np.ones(6), np.full(6, np.nan), np.arange(5)):
            with self.assertRaises(ValueError):
                moves(np.ones(6), bad)
        with self.assertRaises(ValueError):
            moves(np.arange(6.), np.arange(6))

    def test_turnover_is_not_safety(self):
        frozen = np.array([1, 1, 0, 0])
        unsafe = np.array([[0, 1, 0, 0], [1, 0, 1, 1]])
        result = classify(frozen, unsafe)
        self.assertEqual(result['best_net'], 2)
        self.assertEqual(result['profitable_unsafe'], 1)
        self.assertEqual(result['best_safe'], 0)
        self.assertEqual(result['damage_rescue'], 0)
        rows = np.vstack([unsafe, [0, 1, 1, 0]])
        self.assertEqual(classify(frozen, rows)['safe'], 1)
        self.assertEqual(classify(frozen, rows)['damage_rescue'], 0)
        rows = np.vstack([rows, [.5, 1, 0, 0]])
        self.assertEqual(classify(frozen, rows)['damage_rescue'], 1)

    def test_structural_ties_and_roundoff(self):
        args = np.ones(8), np.arange(8), np.zeros((8, 8))
        row, wins = audit_one(*args, np.zeros(8))
        self.assertTrue((wins == .5).all())
        self.assertEqual(row['uncertain'], 0)
        self.assertEqual(row['safe_swaps'], 0)
        row, _ = audit_one(*args, np.full(8, 1e-13))
        self.assertEqual(row['uncertain'], 1)
        self.assertEqual(row['near_nonzero'], 8 * 29)

    def test_no_reuse_across_three_partition_counts(self):
        yes = dict(safe=1, best_safe=1., uniform=.1, uncertain=0)
        no = dict(safe=0, best_safe=0., uniform=-.1, uncertain=0)
        first = [yes] * 16 + [no] * 16
        self.assertEqual(combine([first] * 3)['decision'], 'test')
        self.assertEqual(combine([first, first, first[::-1]])['decision'], 'stop')
        near = [dict(yes, uncertain=1), *first[1:]]
        self.assertEqual(combine([near, first, first])['decision'], 'review_boundary')

    def test_held_replay_matches_nested_controller_direction(self):
        raw = fixture()
        data = prepare(*raw)
        actual = replay(data, 31011)
        folds = np.split(np.random.default_rng(31011).permutation(len(raw[0])), 4)
        ids = folds[0]
        _, scores, alpha = held_policy(data, folds, 0)
        self.assertEqual(alpha, actual[3][0])
        np.testing.assert_array_equal(actual[0][ids], scores)
        np.testing.assert_array_equal(actual[2][ids], evaluate(data, ids, scores, alpha)[:, [0, 2]])
        rows = inspect_rows(data, actual, ids)
        all_rows = inspect_rows(data, actual, range(len(data.w)))
        self.assertEqual(rows, [all_rows[i] for i in ids])
        for x in raw[3:]:
            x[ids] *= -1
        edited = replay(prepare(*raw), 31011)
        np.testing.assert_array_equal(edited[0][ids], actual[0][ids])

    def test_study_rejects_mismatched_ledger_before_any_swap(self):
        data, reference = synthetic()
        reference['partitions'][2]['scales'][1] += .001
        with self.assertRaises(ValueError):
            study(data, reference)

    def test_full_width_2016_physical_swaps(self):
        rng = np.random.default_rng(432)
        w = rng.uniform(.01, 2., 64)
        scores = rng.normal(size=64)
        delta = moves(w, scores)
        self.assertEqual(delta.shape, (2017, 64))
        np.testing.assert_allclose(delta, manual(w, scores), atol=1e-12)
        diff = rng.normal(size=(8, 64))
        gap = rng.normal(size=8)
        row, _ = audit_one(w, scores, diff, gap)
        old = (gap > 0).astype(float)
        all_wins = (gap + delta @ diff.T > 0).astype(float)
        self.assertEqual(row['safe_swaps'], classify(old, all_wins)['safe_swaps'])


def synthetic():
    """Full-size fixture, no text or disk inputs. Integration is opt-in."""
    rng = np.random.default_rng(37001)
    n, k = 256, 64
    data = prepare(
        rng.uniform(.1, 2., (n, k)),
        *rng.normal(size=(2, n, k, 4)),
        rng.uniform(size=(n, 5, k)),
        rng.uniform(size=(n, 5)),
        rng.choice([-1, 1], size=(n, 2)),
    )
    return data, aggregate([partition(data, seed) for seed in SEEDS])


def mirror_check(data):
    """Opposite fine labels, same held orders. No retraining on the mirror."""
    replayed = replay(data, SEEDS[0])
    scores, gaps, _ = replayed[:3]
    topics = [0, 0]
    checked = 0
    for i, w in enumerate(data.w):
        delta = moves(w, scores[i])
        margins = gaps[i] + delta @ data.diff[i].T
        outcomes = accuracy(margins)
        mirror = outcomes.copy()
        mirror[:, :4] = accuracy(-margins[:, :4])
        # Reversing both binary signs reverses all four directed fine edges
        # up to a permutation. Coarse labels do not change.
        pair_total = (outcomes[:, :4] + mirror[:, :4]).sum(1)
        np.testing.assert_array_equal(pair_total, np.full(len(delta), 4.))
        base = accuracy(gaps[i])
        reversed_base = base.copy()
        reversed_base[:4] = 1 - base[:4]
        topics[0] += classify(base, outcomes)['safe']
        topics[1] += classify(reversed_base, mirror)['safe']
        checked += len(delta)
    return dict(actions_checked=checked, safe_topics=topics)


if __name__ == '__main__':
    import json

    data, reference = synthetic()
    result = dict(synthetic=True, result=study(data, reference), mirror=mirror_check(data))
    print(json.dumps(result, allow_nan=False))
