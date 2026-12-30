"""Synthetic tests of group correction, cross-fit isolation and decisions."""

import unittest

import numpy as np
from scipy import sparse

from l2_frontgap import SIZE, compile_index, contributions, design, fit, groups
from l2_frontgap_run import candidates, collect, decision


class FrontGapTest(unittest.TestCase):
    def test_design(self):
        head = sparse.csr_matrix([[1., 0., 1., 2.], [0., 1., 0., 0.], [1., 1., 0., 1.]])
        q = np.array([2., 5., 3., 6.])
        inc = head.copy()
        inc.data[-1] += 2.
        label = groups(head, inc, np.diff(head.tocsc().indptr))
        self.assertEqual(label.tolist(), [12, 13, 14, 12, 12, 13, 14])
        ids = np.array([2, 0])
        cols = design(head, label, ids, q)
        np.testing.assert_array_equal(cols[:, 12:15], [[2., 5., 6.], [2., 3., 12.]])
        w = np.zeros(SIZE)
        w[12:15] = [.5, -.5, .25]
        out = compile_index(head, label, w)
        np.testing.assert_allclose(out[ids] @ q, cols @ (1. + w))

    def test_front(self):
        s = np.full(15, 1.)
        np.testing.assert_array_equal(candidates(s), np.arange(11))
        s[1:] = 0.
        np.testing.assert_array_equal(candidates(s), [0])

    def test_invariance(self):
        rng = np.random.default_rng(5)
        mat = rng.random((17, SIZE))
        y = rng.random(17)
        a = contributions(mat, y, np.random.default_rng(33), verify=True)
        b = contributions(mat + 2., y + 3., np.random.default_rng(33), verify=True)
        np.testing.assert_allclose(a[1], b[1], atol=1.e-12)
        np.testing.assert_allclose(a[2][1:], b[2][1:], atol=1.e-12)
        self.assertGreater(np.max(np.abs(a[2][0] - b[2][0])), .1)

    def test_bounded(self):
        a = np.eye(SIZE)
        rhs = np.ones((3, SIZE))
        rhs[1] = .101
        rhs[2] = -2.
        w = fit(a, a, rhs)
        for name, value in (('Gap', .1), ('Point', .5), ('Sham', -.5)):
            np.testing.assert_allclose(w[name], value)

    def test_no_held_queries(self):
        rng = np.random.default_rng(44)
        orig = sparse.csr_matrix(rng.integers(1, 9, size=(40, 18)).astype(float))
        head = orig.copy()
        head.data[head.data < 4] = 0.
        head.eliminate_zeros()
        label = groups(head, head, np.diff(orig.tocsc().indptr))
        q = rng.random((30, 18))
        folds = np.arange(30) % 5
        a, _ = collect(sparse.csr_matrix(q), orig, head, label, folds)
        q[folds == 1] = rng.random((6, 18))
        b, _ = collect(sparse.csr_matrix(q), orig, head, label, folds)
        for key in a:
            np.testing.assert_array_equal(a[key][1], b[key][1])
        self.assertTrue(np.any(a['Gap'][0] != b['Gap'][0]))

    def test_gates(self):
        delta = {k: {m: dict(mean=.002, ci=[.0001, .004]) for m in ('ndcg', 'recall')}
                 for k in ('Point', 'Cut', 'Sham', 'Original', 'WordOriginal')}
        costs = {p + k: dict(mean=n, count=n, p95=n)
                 for p in ('', 'Word') for k, n in [('Original', 100), ('Cut', 70)]}
        err = dict(Gap=[.1, .1], Cut=[.05, .2], Point=[.05, .25])
        self.assertTrue(decision(delta, err, costs)['replicate'])
        err['Gap'][1] = .23
        self.assertFalse(decision(delta, err, costs)['gap'])
        delta['WordOriginal']['recall']['ci'][0] = -.003
        self.assertFalse(decision(delta, err, costs)['guard'])
