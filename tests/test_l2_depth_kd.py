"""Invariants for depth-conditioned local margin distillation."""

import unittest

import numpy as np

from l2_depth_kd import ARMS, P, RADIUS, contrast, decision, design, features, fit, moves, objective, project


def sample():
    rng = np.random.default_rng(27301)
    items = []
    for n in (2, 3, 7):
        h = 2. + rng.normal(size=n + 32) * .1
        x = rng.normal(size=(n + 32, P)) * .03
        y = np.arange(n) % 2
        d = rng.normal(size=(32, 2))
        items.append(design(h, x, y, d))
    return items


class DepthTest(unittest.TestCase):
    def test_equal_offsets_and_permanent_ties(self):
        w = np.array([1., 2., 4.])
        a = np.array([[1., 1.], [0., .5], [.3, .1]])
        b = a[:, ::-1]
        x = features(w, a, b, np.array([.7, .8]))
        np.testing.assert_allclose(w @ x, 0., atol=1.e-14)
        beta = project(np.arange(P, dtype=float))
        for arm in ARMS:
            m = moves(x, beta, arm)
            assert m.min() >= .5 and m.max() <= 1.5
            np.testing.assert_allclose(m @ w, w.sum())
        constant = features(w[:1], a[:1], b[:1], np.ones(2))
        np.testing.assert_array_equal(constant, np.zeros((1, P)))
        with self.assertRaises(ValueError):
            moves(x, np.ones(P), 'Depth')

    def test_bank_excludes_judged_before_sorting(self):
        h = np.r_[4., np.ones(40), 2.]
        np.testing.assert_array_equal(contrast(h, [0, 3]), np.r_[41, 1, 2, 4:33])
        with self.assertRaises(ValueError):
            contrast(h, np.arange(15))

    def test_pair_identity_and_offset(self):
        rng = np.random.default_rng(715)
        h = rng.random(36)
        a = rng.normal(size=(36, P))
        grade = np.array([0, 0, 0, 1])
        target = rng.normal(size=(32, 2))
        y, e = design(h, a, grade, target)
        assert y.shape == (3, P + 1)
        np.testing.assert_allclose(e, design(h, a, grade, target + 4.)[1], atol=1.e-13)
        beta = project(rng.normal(size=P))
        delta = e[:, 0] + e[:, 2:] @ beta
        pairs = delta[:, None] - delta[None, :]
        np.testing.assert_allclose(.25 * np.mean(pairs ** 2), .5 * np.mean(delta ** 2))
        with self.assertRaises(ValueError):
            design(h, a, grade, np.zeros_like(target))

    def test_derivative_and_solution(self):
        for mode in ARMS:
            with self.subTest(mode=mode):
                self.verify_mode(mode)

    def verify_mode(self, mode):
        items = sample()
        evaluate, audit, bound = objective(items, mode)
        v = np.linspace(-.02, .02, P)
        _, grad = evaluate(v)
        numeric = [(evaluate(v + d)[0] - evaluate(v - d)[0]) / 2.e-6 for d in np.eye(P) * 1.e-6]
        np.testing.assert_allclose(grad, numeric, atol=1.e-8, rtol=0.)
        beta, stats = fit(items, mode)
        assert stats['norm'] <= RADIUS + 1.e-12 and stats['mapping'] <= 1.e-7
        assert bound >= 1. and stats['objective'] <= evaluate(np.zeros(P))[0]
        self.assertAlmostEqual(stats['teacher'], audit(beta)['teacher'])
        if mode == 'Final':
            np.testing.assert_array_equal(beta[4:], np.zeros(P - 4))

    def test_swapping_teacher_only_swaps_distillation(self):
        items = sample()
        swapped = [(pairs, np.column_stack([e[:, 1], e[:, 0], e[:, 2:]])) for pairs, e in items]
        for left, right in [('Depth', 'Wrong'), ('Human', 'Human')]:
            np.testing.assert_allclose(fit(items, left)[0], fit(swapped, right)[0], atol=1.e-12)

    def test_gate_includes_wrong_teacher(self):
        rows = dict(Hybrid=dict(human=1., teacher=1.), Wrong=dict(teacher=.6), Depth=dict(human=.9, teacher=.6))
        assert not decision(rows)['advance']
        rows['Depth']['teacher'] = .59
        assert decision(rows)['advance']


if __name__ == '__main__':
    unittest.main()
