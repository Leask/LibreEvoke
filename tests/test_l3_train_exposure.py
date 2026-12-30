"""Independent checks of train-time exposure and retrospective accounting."""

from itertools import permutations, product
import unittest

import numpy as np

from l3_train_credit import decompose, report
from l3_train_exposure import (
    Bank, DISCOUNT, FLOOR, anchored_guard, encode, exposure, fit, guard, margins,
    match_transport, objective, worst_loss, zero_price,
)


def dcg(scores, gains, k=10):
    # Independent average over positions for each document, not a sorted slate.
    paid = 0.
    for s, g in zip(scores, gains, strict=True):
        if s > 0:
            start = sum(scores > s)
            end = start + sum(scores == s)
            paid += g * sum(1. / np.log2(r + 2.) for r in range(start, min(k, end))) / (end - start)
    return paid


def example():
    rng = np.random.default_rng(3901)
    w = np.array([.1, .4, 0., .2, .3])
    return Bank(w, rng.normal(size=(5, 3)), rng.normal(size=(5, 3)),
                rng.random((22, 5)), rng.random(22), np.array([1, -1]))


def repair_case():
    # At (.4,.6) the known winners are behind by .2. Moving .1 toward
    # the first key ties all four fine margins. The bank never sees grades.
    hits = np.zeros((22, 2))
    hits[[0, 3], 0] = 1.
    hits[[1, 2], 1] = 1.
    lex = np.r_[np.zeros(5), np.linspace(.41, .57, 17)]
    repair = Bank(np.array([.4, .6]), np.eye(2), np.eye(2), hits,
                  lex, np.array([1, -1]))
    return repair


def schedule_check():
    """Two algebra controls; no search over hyperparameters or seeds."""
    idle, repair = example(), repair_case()
    results = {}
    for name, b, alpha, temp in (('idle', idle, .3, .5), ('repair', repair, 1., .1)):
        rows = {}
        for arm in ('plain', 'flat', 'rank', 'displaced', 'anchors'):
            m, trace = fit([b] * 192, alpha, temp, arm, 31011)
            terms, _, trained = objective(b, m, alpha, temp, arm)
            np.testing.assert_array_equal(encode(b.weights, b.states, b.basis, m), trained)
            np.testing.assert_allclose(terms, trace['end'])
            rows[arm] = dict(trace, query=trained.tolist())
        results[name] = dict(price=zero_price(b, alpha, temp), arms=rows)
    return results


class Exposure(unittest.TestCase):
    def test_cutoff_ties(self):
        x = np.r_[np.arange(20., 11., -1.), 1., 1., 1.]
        np.testing.assert_allclose(exposure(x)[-3:], DISCOUNT[-1] / 3.)
        np.testing.assert_allclose(exposure(x[::-1])[::-1], exposure(x))
        a = np.r_[x, 0.]
        b = np.r_[x[::-1], 0.]
        self.assertAlmostEqual(guard(a, b)[0], guard(x, x[::-1])[0])
        self.assertEqual(guard(a, b)[1][-1], 0.)
        self.assertEqual(worst_loss(a * 0., a * 0.), 0.)
        self.assertEqual(guard(a * 0., a * 0.)[0], 0.)

    def test_all_permutations(self):
        b = np.array([4., 3., 3., 1.])
        v = np.array(list(permutations(DISCOUNT[:4])))
        old = dcg(b, np.eye(4)[0])
        self.assertEqual(old, 1.)
        e0 = np.array([dcg(b, g) for g in np.eye(4)])
        for row in product((.25, 1., 3.), repeat=4):
            x = np.array(row)
            z = 2. * x - b
            value, grad = guard(b, x)
            self.assertAlmostEqual(value, max((v - e0) @ z))
            actual = np.array([dcg(x, g) for g in np.eye(4)])
            self.assertGreaterEqual(value + 1e-12, (e0 - actual) @ (b - 2. * x))
            self.assertAlmostEqual(grad.sum(), 0.)
            # Subgradient inequality, including auxiliary ties.
            for other in (x[::-1], b, 1.1 * b):
                rhs = value + grad @ (other - x)
                self.assertGreaterEqual(guard(b, other)[0] + 1e-12, rhs)

    def test_possible_loss_by_brute_force(self):
        for b, x in [(np.array([3., 2., 2., 0.]), np.array([1., 3., 1., 0.])),
                     (np.ones(4), np.array([1., 3., 4., 2.])),
                     (np.arange(12., 0., -1), np.arange(1., 13.))]:
            if len(b) == 12:
                # Cross ten via a small candidate set of relevance assignments.
                b = np.r_[np.arange(20., 12., -1.), 1., 1., 1., 1.]
                x = np.r_[np.arange(20., 12., -1.), 1., 2., 3., 4.]
                gains = (np.r_[np.zeros(8), r] for r in product((0, 1, 3), repeat=4))
            else:
                gains = (np.array(r) for r in product((0, 1, 3), repeat=4))
            maximum = 0.
            for rel in gains:
                if rel.any():
                    ideal = dcg(np.sort(rel)[::-1], np.sort(rel)[::-1])
                    maximum = max(maximum, (dcg(b, rel) - dcg(x, rel)) / ideal)
            self.assertAlmostEqual(worst_loss(b, x), maximum)

    def test_blind_spots(self):
        old = np.array([2., 1.])
        # Same top ten, swapped ranks, arbitrarily small price near ties.
        self.assertAlmostEqual(guard(old, old[::-1], flat=True)[0], 0.)
        self.assertGreater(guard(old, old[::-1])[0], 0.)
        near = np.array([1. + 1e-10, 1.])
        self.assertLess(guard(near, near[::-1])[0], 2e-10)
        self.assertGreater(worst_loss(near, near[::-1]), .36)
        self.assertEqual(worst_loss(old, old * .4), 0.)
        self.assertGreater(guard(old, old * .4)[0], 0.)
        self.assertEqual(guard(old, old + 12.)[0], 0.)
        self.assertGreater(dcg(old[::-1], [0, 1]), dcg(old, [0, 1]))

    def test_human_does_not_label_background(self):
        b = example()
        scores = np.arange(9.)
        value, grad = margins(scores, b.signs)
        pairs = [(0, 1), (0, 2), (3, 1), (3, 2)] + [(p, 4) for p in range(4)]
        want = np.mean([np.log1p(np.exp(scores[j] - scores[i])) for i, j in pairs])
        self.assertAlmostEqual(value, want)
        self.assertFalse(grad[5:].any())

    def test_conflict_certificate(self):
        b = repair_case()
        old = b.hits @ b.weights + b.lexical
        initial = margins(old / .1, b.signs)[0]
        # A feasible permutation exchanges the two pairs of positions.
        # Even the lower bound at a tie exceeds all available loss.
        for flat in (True, False):
            sum_top = 2. * DISCOUNT.mean() if flat else DISCOUNT[:2].sum()
            self.assertGreater(2. * sum_top, initial)
            for mass in (.5, .5001, .6, .99):
                new = b.hits @ [mass, 1. - mass] + b.lexical
                price = guard(old / .1, new / .1, flat=flat)[0]
                lower = (40. * mass - 18.) * sum_top
                self.assertGreaterEqual(price + 1.e-12, lower)
                self.assertEqual(anchored_guard(old, new)[0], 0.)

    def test_anchors_are_not_safety_guarantees(self):
        old = np.array([4., 3., 2., 1., .1, .2, .3])
        drop = old.copy()
        drop[0] = .01
        self.assertGreater(worst_loss(old, drop), .6)
        self.assertEqual(anchored_guard(old, drop)[0], 0.)
        rise = old.copy()
        rise[5:] += 5.
        cost, grad = anchored_guard(old, rise)
        self.assertGreater(cost, 0.)
        self.assertTrue(np.any(grad[5:] > 0))
        self.assertFalse(grad[:5].any())

    def test_analytic_gradients(self):
        bank = example()
        m = np.arange(9).reshape(3, 3) / 8. - .4
        costs = []
        for arm in ('plain', 'flat', 'rank', 'displaced', 'anchors'):
            def run(w):
                return objective(bank, w, .33, .4, arm)
            terms, grad, new = run(m)
            self.assertTrue((new >= FLOOR * bank.weights).all())
            self.assertAlmostEqual(new.sum(), bank.weights.sum())
            self.assertEqual(new[2], 0.)
            costs.append(terms)
            for i, j in np.ndindex(m.shape):
                step = np.zeros_like(m)
                step[i, j] = 1.e-6
                diff = (run(m + step)[0].sum() - run(m - step)[0].sum()) / 2.e-6
                self.assertAlmostEqual(diff, grad[i, j], places=6)
        np.testing.assert_allclose(np.diff(np.array(costs)[:, :2], axis=0), 0.)
        self.assertEqual(costs[0][2], 0.)
        self.assertGreater(min(t[2] for t in costs[1:]), 0.)
        self.assertNotAlmostEqual(costs[2][2], costs[3][2])

    def test_zero_start_and_transport(self):
        b = example()
        a = np.zeros((3, 3))
        terms, gradient, q = objective(b, a, .3, .5, 'rank')
        np.testing.assert_array_equal(q, b.weights)
        self.assertEqual(terms[1:].sum(), 0.)
        self.assertGreater(np.linalg.norm(gradient), 0.)
        w = np.array([1., 2., 1., 0.])
        actions = np.array([[2., 1., 1., 0.], [.75, 2., 1.25, 0.]])
        result = match_transport(w, actions)
        np.testing.assert_allclose(result[0], [1.25, 1.75, 1., 0.])
        np.testing.assert_allclose(result[1], actions[1])
        np.testing.assert_allclose(match_transport(w, np.vstack([actions, w])), [w] * 3)

    def test_fail_closed(self):
        b = example()
        for obj in ([1., 1.], [1., -1.], [np.nan, 0.], [0., 0.]):
            with self.assertRaises(ValueError):
                guard(np.array([1., 0.]), np.array(obj))
        with self.assertRaises(ValueError):
            objective(b._replace(signs=np.zeros(2)), np.eye(3), .8, .4, 'plain')
        with self.assertRaises(ValueError):
            match_transport(np.ones(2), np.array([[1., 1.], [0., 2.]]))

    def test_no_descent_certificate(self):
        b = example()
        small = b._replace(hits=b.hits / 50.)
        self.assertLess(zero_price(small, .3, 1.), 1.)
        start = objective(small, np.zeros((3, 3)), .3, 1., 'plain')[0].sum()
        for a in np.random.default_rng(12).normal(size=(12, 3, 3)):
            self.assertGreater(objective(small, a, .3, 1., 'plain')[0].sum(), start)
        other = b._replace(hits=np.zeros_like(b.hits))
        self.assertEqual(zero_price(other, .3, 1.), 0.)

    def test_schedule_and_inference(self):
        result = schedule_check()
        orders = set()
        for name, data in result.items():
            for trace in data['arms'].values():
                self.assertEqual(trace['steps'], 64)
                self.assertEqual(trace['start'][1:], [0., 0.])
                self.assertEqual(trace['idle_certified'], 192 if name == 'idle' else 0)
                orders.add(trace['order'])
                if name == 'idle':
                    self.assertFalse(trace['interpretable'])
        self.assertEqual(len(orders), 1)
        easy = result['repair']['arms']['plain']
        self.assertTrue(easy['interpretable'])
        self.assertGreater(easy['query'][0], .5)
        for arm in ('flat', 'rank'):
            self.assertLess(result['repair']['arms'][arm]['query'][0], .5)
        anchor = result['repair']['arms']['anchors']
        self.assertEqual(anchor['query'], easy['query'])
        self.assertFalse(anchor['interpretable'])
        with self.assertRaises(ValueError):
            fit([example()] * 191, .3, .5, 'rank', 31011)

    def test_ledgers(self):
        result = report()
        rows = result['bengali']['cases']
        self.assertEqual(len(rows), 8)
        self.assertEqual(result['t2']['increase_in_capacity']['pairs'], 298)
        for name in ('10_judged_Simplex', '10_all_Simplex'):
            self.assertEqual(rows[name]['negative_draws_at_least'], 3890)
        self.assertLess(rows['10_judged_Simplex']['undo_sibling_drops'], -.019)
        self.assertGreater(rows['10_all_Simplex']['undo_sibling_drops'], .024)
        with self.assertRaises(ValueError):
            decompose({key: dict(mean=1., ci=[1., 1.]) for key in (
                'net', 'recovered', 'target_extra', 'target_harm',
                'sibling_gain', 'sibling_harm', 'tie_cost')}, 4096)


if __name__ == '__main__':
    unittest.main()
