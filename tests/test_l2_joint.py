"""Exact finite checks for the L2.20a transfer experiment."""

import unittest

import numpy as np
from scipy import sparse

from l2_joint import apply, decide, groups, moments, solve


class TestJoint(unittest.TestCase):
    def test_bins(self):
        a = np.zeros((100, 6))
        b = np.zeros_like(a)
        for j, df in enumerate([2, 2, 20, 20, 22, 22]):
            a[:df, j] = 1.
            b[:df // 2 - j % 2, j] = 1.
        full, short = sparse.csr_matrix(a), sparse.csr_matrix(b)
        bins = groups(full, short)
        np.testing.assert_array_equal(bins, np.arange(6))
        x = apply(short, bins, np.array([0., 0., .1, -.1, 0., 0.]))
        np.testing.assert_array_equal(x.indices, short.indices)
        self.assertEqual(x[0, 2], np.float16(1.1))
        with self.assertRaises(ValueError):
            apply(short, bins, np.full(6, .05))

    def test_direct(self):
        rng = np.random.default_rng(24)
        x = rng.random((41, 10))
        q = rng.random((20, 10))
        kept = x * (x > .45)
        sizes = np.array([3] + [2] * 19)
        bins = np.arange(10) % 4
        args = [sparse.csr_matrix(a) for a in (q, x, kept)]
        g = moments(*args, bins, sizes, 3.)
        names = ['Joint', 'Pool', 'Sham']
        direct = {key: np.zeros((7, 7)) for key in names}
        rng = np.random.default_rng(22020)
        for v, end, n in zip(q, sizes.cumsum(), sizes, strict=True):
            score = np.column_stack([kept[:, bins == k] @ v[bins == k] for k in range(6)])
            score = np.column_stack([score, (x - kept) @ v]) / 3.
            for name in names:
                z = score if name == 'Pool' else score[end - n:end]
                z = z - z.mean(axis=0)
                if name == 'Sham':
                    z[:, -1] = rng.permutation(z[:, -1])
                direct[name] += z.T @ z / len(z) / len(q)
        for name in names:
            np.testing.assert_allclose(g[name], direct[name], atol=1.e-12)
        np.testing.assert_allclose(g['Independent'][:, 6], g['Joint'][:, 6])
        np.testing.assert_allclose(g['Independent'][:6, :6], np.diag(g['Joint'].diagonal()[:6]))
        for gram in g.values():
            self.assertLessEqual(solve(gram)['kkt'], 1.e-10)

    def test_vertices_and_singular(self):
        for u in [np.arange(6) * .02 - .05, np.array([1., 0., 0., 0., 0., -1.]),
                  np.array([1., -1.] * 3)]:
            v = np.column_stack((np.eye(6), u))
            solution = solve(v.T @ v)
            np.testing.assert_allclose(solution['u'], u.clip(-.25, .25), atol=1.e-10)
        np.testing.assert_allclose(solve(np.zeros((7, 7)))['u'], 0.)
        with self.assertRaises(ValueError):
            solve(-np.eye(7))

    def test_transfer_gate(self):
        def result(src):
            return dict(source=src, stats={'Joint': dict(variance=.09), 'Energy': dict(variance=.1)},
                        diffs={k: dict(variance=dict(ci=[-.02, -.01], mean=-.015),
                                      ndcg=dict(ci=[0., .004], mean=.002),
                                      strict=dict(ci=[-.002, .002]), known_e_100=dict(mean=-.002))
                               for k in ('Energy', 'Sham', 'Independent', 'Pool', 'zero')})
        r = dict(jp=result('es'), es=result('jp'))
        self.assertTrue(decide(r)['advance'])
        r['jp']['diffs']['Energy']['variance']['ci'][1] = 0.
        self.assertFalse(decide(r)['advance'])
        r['jp']['source'] = 'jp'
        with self.assertRaises(ValueError):
            decide(r)
