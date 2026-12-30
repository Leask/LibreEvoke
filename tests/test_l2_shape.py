"""Synthetic invariants for L2.74; no model or retrieval data required."""

import unittest

import numpy as np
from scipy import sparse

from l2_depth_kd import P, RADIUS
from l2_shape import ARMS, REFS, angular, concordance, decide, fit, losses, partition
from l2_shape_eval import compile_query
from l2_shape_fit import ranked, train_sets


class ShapeTest(unittest.TestCase):
    def test_components(self):
        keys = [{'q1', 'a'}, {'b', 'a'}, {'q2', 'b'}, {'c'}, {'d'}, {'e'}, {'f'}]
        fold, group = partition(keys, 3)
        np.testing.assert_array_equal(group, [0, 0, 0, 1, 2, 3, 4])
        np.testing.assert_array_equal(fold, [0, 0, 0, 1, 2, 1, 2])
        with self.assertRaises(ValueError):
            partition([{'a'}, {'a'}, {'b'}], 3)

    def test_row_invariance(self):
        rng = np.random.default_rng(743)
        x, y = rng.normal(size=(2, 9, 32))
        scale = rng.uniform(.1, 10., size=(9, 1))
        l, g = angular(x, y)
        r, a = angular(x * scale + 4., y * 3. - 1.)
        self.assertAlmostEqual(l, r)
        np.testing.assert_allclose(a * scale, g, atol=1.e-12)
        np.testing.assert_allclose(g.sum(1), 0., atol=1.e-12)
        np.testing.assert_allclose((g * x).sum(1), 0., atol=1.e-12)
        self.assertAlmostEqual(angular(x, -x)[0], 2.)
        with self.assertRaises(ValueError):
            angular(np.ones_like(x), y)

    def test_objective(self):
        rng = np.random.default_rng(27401)
        pairs = [rng.normal(size=(n, P + 1)) for n in range(1, 9)]
        base, t, other = rng.normal(size=(3, 8, 32))
        jac = rng.normal(size=(8, 32, P))
        human, aux = losses(pairs, base, jac, t, other)
        x = rng.normal(size=P) * .02
        for arm in ARMS:
            with self.subTest(arm=arm):
                grad = aux(x, arm)[1]
                numeric = [(aux(x + d, arm)[0] - aux(x - d, arm)[0]) / 2.e-6 for d in np.eye(P) * 1.e-6]
                np.testing.assert_allclose(grad, numeric, atol=1.e-8)
                v, info = fit(human, aux, arm)
                self.assertLessEqual(np.linalg.norm(v), RADIUS + 1.e-8)
                self.assertLess(info['kkt'], 1.e-4)
                if arm != 'Free':
                    self.assertLessEqual(human(v)[0], human(np.zeros(P))[0] + 1.e-9)

    def test_finite_guard(self):
        def human(v):
            return v[0] + 10. * v[1] ** 2, np.r_[1., 20. * v[1], np.zeros(P - 2)]

        def auxiliary(v, _):
            return -v[0] - v[1], np.r_[-1., -1., np.zeros(P - 2)]

        _, safe = fit(human, auxiliary, 'Shape')
        _, free = fit(human, auxiliary, 'Free')
        self.assertGreater(free['human_delta'], 0.)
        self.assertLessEqual(safe['human_delta'], 1.e-9)

    def test_opponents(self):
        ids = [(np.arange(35), None), (np.array([35]), None), (np.array([36]), None)]
        pool = train_sets([0, 1], ids, [2])
        np.testing.assert_array_equal(pool, np.arange(36))
        answer = ranked(np.r_[np.ones(36), 9.], pool, [0])
        np.testing.assert_array_equal(answer, np.arange(1, 33))
        self.assertEqual(concordance(np.ones(4), np.arange(4)), .5)

    def test_query(self):
        q = sparse.csr_matrix(([.5, .5, .1, .2, .2], [0, 12, 32769, 4, 5], [0, 3, 5]), shape=(2, 32770))
        x = np.zeros((4, P))
        x[:, 0] = [1., -1., 1., -1.]
        weights = np.zeros((2, P))
        weights[:, 0] = [.1, -.1]
        v = compile_query('Shape', q, x, dict(fold=np.array([1, 0]), Shape=weights))
        np.testing.assert_array_equal(v.indices, q.indices)
        np.testing.assert_allclose(v.data, [.45, .55, .1, .22, .18])

    def test_no_surrogate_promotion(self):
        stats = {ref: {m: dict(mean=.006, ci=[.001, .009]) for m in ('ndcg', 'recall', 'order')} for ref in REFS}
        self.assertTrue(decide(stats)['advance'])
        stats['Wrong']['ndcg']['ci'][0] = 0.
        self.assertFalse(decide(stats)['advance'])


if __name__ == '__main__':
    unittest.main()
