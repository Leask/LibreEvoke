"""Competitor and objective checks for offline gap distillation."""

import unittest

import numpy as np

from l2_projection_distill import decide
from l2_projection_front import competitors, leaders, moments, offsets, omission, risk, solve


class FrontTest(unittest.TestCase):
    def test_overlap_and_ties(self):
        a = np.array([9, 1, 2, 3, 3, 3, 3, 3, 8, 0, 0])
        valid = np.arange(1, 11)
        np.testing.assert_array_equal(leaders(a, valid, 2), [8, 3])
        h, r = competitors(a, a[::-1], valid, np.random.default_rng(4), 2)
        np.testing.assert_array_equal(h, [2, 3, 8, 10])
        self.assertEqual(len(r), 4)
        self.assertFalse(set(h) & set(r))
        self.assertNotIn(0, r)

    def test_no_contrast(self):
        gram, rhs, value = moments(np.ones((4, 3)), np.array([True, False, True]), True)
        self.assertEqual(gram.sum() + rhs.sum() + value, 0.)

    def test_omission_excludes_retained(self):
        e = np.eye(3)[None]
        m = omission(e, np.array([[0., 1., 3.]]))
        np.testing.assert_allclose(m, [[0., .25, .75]])
        np.testing.assert_allclose(offsets(e, m, np.eye(3)), m)

    def test_equivalent_gap_gradient(self):
        rng = np.random.default_rng(114)
        x = rng.random((6, 9, 4))
        keep = np.array([True, False, True, False])
        data = [moments(v, keep, True) for v in x]
        design = tuple(map(np.stack, zip(*data)))
        e, m = rng.random((6, 4, 3)), rng.random((6, 3))
        w, d = rng.normal(size=(2, 3, 3))
        slope = (risk(e, m, design, w + d)[0] - risk(e, m, design, w - d)[0]) / 2.
        self.assertAlmostEqual(slope, (risk(e, m, design, w)[2] * d).sum())
        z, trace = solve(e, m, design)
        self.assertLess(trace[-1, 1], trace[0, 1])
        self.assertLessEqual(np.linalg.norm(z, 2), .2500000001)

    def test_not_a_surrogate_gate(self):
        delta = {k: dict(ndcg=dict(mean=.01, ci=[.001, .02]), recall=dict(ci=[0., .01]))
                 for k in ('Hybrid', 'Token', 'Wrong', 'Mask', 'Random')}
        errors = dict(Front=.4, Mask=.5)
        cost = dict(Token=dict(mean=20, p95=30), Front=dict(mean=18, p95=27))
        self.assertTrue(decide(delta, errors, cost)['advance'])
        delta['Wrong']['ndcg']['ci'][0] = 0.
        self.assertFalse(decide(delta, errors, cost)['advance'])


if __name__ == '__main__':
    unittest.main()
