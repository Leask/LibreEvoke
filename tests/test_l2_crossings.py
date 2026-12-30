"""Analytic and adversarial checks for the L2.36 estimator."""

import unittest

import numpy as np
from scipy.stats import norm

from l2_boundaries import D, SLOPE
from l2_crossings import ARMS, CONTROL, accounting, covariance, decide, direction, gradient
from l2_metrics import GAIN


class TestCrossings(unittest.TestCase):
    def test_two(self):
        y = np.array([3, 0])
        for gap in (-.3, 0., .6):
            s = np.array([gap, 0.])
            c = np.array([[2., 1.], [1., 3.]])
            density = norm.pdf(gap, scale=np.sqrt(3.))
            expected = np.array([density, -density])
            np.testing.assert_allclose(direction(s, y, c, 'Joint', 3), SLOPE[0] * expected)
            np.testing.assert_allclose(direction(s, y, c, 'Wins', 3), expected)

    def test_three_against_exact_conditional_probability(self):
        y = np.array([0, 3, 2])
        s = np.array([1., .5, -.4])
        c = np.array([[2., .6, .3], [.6, 1., .4], [.3, .4, 1.]])
        expected = np.zeros(3)
        ideal = np.sort(GAIN[y])[::-1] @ D[:3]
        for i, j, k in ((1, 0, 2), (1, 2, 0), (2, 0, 1)):
            # Given item i and j tying, only k can be above the tie.
            v = np.eye(3)[i] - np.eye(3)[j]
            w = np.eye(3)[k] - np.eye(3)[i]
            var, cross = v @ c @ v, v @ c @ w
            mean = w @ s - cross * (v @ s) / var
            sd = np.sqrt(w @ c @ w - cross ** 2 / var)
            p = norm.cdf(mean / sd)
            drop = (1. - p) * SLOPE[0] + p * SLOPE[1]
            expected += v * (GAIN[y[i]] - GAIN[y[j]]) * norm.pdf(v @ s, scale=np.sqrt(var)) * drop / ideal
        z = np.random.default_rng(42).standard_normal((65536, 3))
        actual = gradient(s, y, c, z)
        np.testing.assert_allclose(actual, expected, atol=.0005, rtol=0.)

    def test_invariance_and_constant_fallback(self):
        rng = np.random.default_rng(97)
        f = rng.normal(size=(15, 6))
        s = rng.normal(size=15)
        y = np.arange(15) % 4
        for arm in ARMS:
            c = covariance(f, .25, 6, arm)
            gaps = c.diagonal()[:, None] + c.diagonal() - 2. * c
            self.assertAlmostEqual(gaps.sum() / (15 * 14), .5)
            a = direction(s, y, c, arm, 6)
            self.assertAlmostEqual(a.sum(), 0.)
            np.testing.assert_allclose(a, direction(s + 20., y, c, arm, 6), atol=1.e-12)
            np.testing.assert_allclose(a, 2. * direction(2. * s, y, 4. * c, arm, 6), atol=1.e-12)
        np.testing.assert_allclose(covariance(np.ones((4, 2)), 1., 0, 'Joint'), np.eye(4))
        with self.assertRaises(ValueError):
            covariance(f, 0., 2, 'Joint')

    def test_zero_head_and_tie_accounting(self):
        y = np.r_[np.ones(10, dtype=int), 0, 3]
        s = np.r_[np.full(10, 500.), -500., -500.]
        np.testing.assert_equal(direction(s, y, np.eye(12), 'Joint', 0), np.zeros(12))
        a = accounting(s, -s, y, np.array([12]))
        self.assertTrue(a['gain'] > 0.)
        self.assertAlmostEqual(sum(a['added']), a['gain'])
        flat = accounting(s, -s, y * 0, np.array([12]))
        self.assertEqual(flat['gain'] + flat['harm'], 0.)

    def test_decision(self):
        names = (*ARMS, *CONTROL)
        ref = np.ones(5) * .6
        table = {k: (ref, ref, ref) for k in names}
        table['Joint'] = (ref, ref + .01, ref)
        fit = {k: dict(ndcg=float(v[1].mean())) for k, v in table.items()}
        work = {k: dict(count=50, mean=20, p95=40) for k in names}
        impact = {k: dict(harm=0.) for k in names}

        def decision():
            return decide(fit, table, impact, work, dict(Joint=0))

        self.assertTrue(decision()['advance'])
        impact['Joint']['harm'] = .002
        self.assertFalse(decision()['checks']['protection'])
        table['Sham'] = table['Joint']
        self.assertFalse(decision()['checks']['controls'])
        table.pop('Depth')
        with self.assertRaises(ValueError):
            decision()
