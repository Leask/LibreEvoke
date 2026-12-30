"""Independent budget and component checks for the D192 archive analysis."""

from hashlib import sha256
import json
from pathlib import Path
import unittest

import numpy as np

import l3_lexical_priority as p


def brute(score, cost, delta):
    """Explicit pairwise ordering, no sorting, prefixes or trapezoids."""
    weights = []
    for v in score:
        left = cost[score > v].sum() / cost.sum()
        size = cost[score == v].sum() / cost.sum()
        half = min(1., max(0., (.5 - left) / size)) if size else 0.
        weights.append([.5 - left - size / 2, half - .5])
    return np.transpose(weights) @ delta / len(cost)


class TestPriority(unittest.TestCase):
    def setUp(self):
        self.cost = np.array([4, 0, 5, 23, 7])
        self.delta = np.array([[.1, -.4], [0., 0.], [-.3, .4], [.5, .2], [.1, .1]])
        self.scores = np.array([[2., 2., 0., 0., 1.], [6., 4., 2., 0., 6.]])

    def test_ties_zeros_and_reversal(self):
        c, d = self.cost, self.delta
        for s in self.scores:
            expected = brute(s, c, d)
            np.testing.assert_allclose(p.direct(s, c, d), expected, atol=1e-14)
            order = p.ranks(-s, c)
            for sign in [1., -1.]:
                got = p.integrate(order, c, d * sign, np.ones((1, len(c))))
                np.testing.assert_allclose(got[0], -sign * expected, atol=1e-14)

    def test_constant(self):
        n = 3000
        scores = np.ones((2, n))
        out, _ = p.point(np.arange(n) + 1, np.tile(self.delta, (600, 1)), scores)
        np.testing.assert_allclose(out, 0., atol=1e-13)

    def test_recompute_tie_costs_every_draw(self):
        groups = np.array([40, 7, 7, 7, 10])
        seed = 711
        boot, pin = p.resample(groups, self.cost, self.delta, self.scores, seed, 73)
        draw = np.random.default_rng(seed).integers(3, size=(73, 3), dtype=np.int32)
        self.assertEqual(pin, sha256(draw.tobytes()).hexdigest())
        for k, row in enumerate(draw):
            ids = np.concatenate([np.flatnonzero(groups == g) for g in np.unique(groups)[row]])
            for j, s in enumerate(self.scores):
                for i, c in enumerate([np.ones_like(ids), self.cost[ids]]):
                    expected = brute(s[ids], c, self.delta[ids])
                    np.testing.assert_allclose(boot[k, i, j], expected, atol=1e-14)

    def test_permutation_and_corruption(self):
        c, d, scores = self.cost, self.delta, self.scores
        rev = np.arange(4, -1, -1)
        expected, bound = p.point(c, d, scores)
        alt, other = p.point(c[rev], d[rev], scores[:, rev])
        np.testing.assert_allclose(alt, expected, atol=1e-14)
        np.testing.assert_allclose(other, bound, atol=1e-14)
        self.assertGreater(abs(brute(scores[0, rev], c, d) - expected[1, 0]).max(), .01)
        with self.assertRaises(ValueError):
            p.checked(b'scrambled', 'Antique', json.loads(Path(p.PRIOR).read_bytes()))

    def test_exact_spend_oracles(self):
        cost = np.array([3, 1])
        delta = np.array([[.5, 0.], [0., 1.]])
        values, bound = p.point(cost, delta, np.array([[4, 2], [2, 4]]))
        np.testing.assert_allclose(values[1, 0, 1], [1 / 24, -.25])
        np.testing.assert_allclose(bound[1, 1], [1 / 24, .25])
        np.testing.assert_allclose(bound[0, 1], [.125, .25])

    def test_cells(self):
        sub = p.cells(self.delta)
        self.assertEqual(sub['gain_loss']['n'], 1)
        self.assertEqual(sub['loss_gain']['n'], 1)
        self.assertEqual(sub['tie_tie']['n'], 1)
        np.testing.assert_allclose(np.sum([v['net'] for v in sub.values()], axis=0),
                                   self.delta.mean(0))

    def test_refuse_empty_budget(self):
        with self.assertRaises(ValueError):
            p.ranks(self.cost, self.cost * 0)
        with self.assertRaises(ValueError):
            p.direct(np.arange(5), self.cost, np.ones((5, 2)))

    def test_gate_not_selected_by_high_aggregate(self):
        a = np.zeros((2, 4, 2, 2))
        a[:, 0, :, 0] = .01
        macro = p.describe(a, np.stack([a, a]))
        domains = {'A': dict(estimates=macro)}
        self.assertTrue(p.advance(domains, macro))
        a[0, 0, 0, 0] = -.01
        domains['B'] = dict(estimates=p.describe(a, np.stack([a, a])))
        self.assertFalse(p.advance(domains, macro))
        a[0, 0, 0, 0] = .01
        a[1, 0, 0, 1] = -.003
        self.assertFalse(p.advance({'A': domains['A']}, p.describe(a, np.stack([a, a]))))


if __name__ == '__main__':
    unittest.main()
