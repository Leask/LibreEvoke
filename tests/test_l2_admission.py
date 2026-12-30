"""Column-wise quota, matched comparisons and offline learning."""

import unittest

import numpy as np
from scipy import sparse

from l11_metrics import cut
from l2_admission import Catalog, METHODS, MODES, learn, objective, train


class AdmissionTest(unittest.TestCase):
    def setUp(self):
        self.d = sparse.csr_matrix(np.array([
            [1., 2., 3., 4., 0.],
            [2., 4., 1., 1., 0.],
            [3., 3., 4., 0., 1.],
            [1., 0., 1., 1., 5.],
            [0., 5., 1., 2., 2.],
        ], dtype='f4'))
        self.c = Catalog(self.d, np.arange(5), 1, 2)

    def targets(self):
        p = self.c.pool
        self.assertGreater(len(p), 0)
        return dict(doc=self.c.doc[p], key=self.d.indices[p], rank=self.c.rank[p],
                    credit=np.arange(len(p) * 3).reshape(len(p), 3).astype(float))

    def test_sampling(self):
        data = self.targets()
        pos, others = self.c.sample(data, np.random.default_rng(33))
        np.testing.assert_array_equal(pos, self.c.pool)
        for p, rivals in zip(pos, others, strict=True):
            self.assertNotIn(p, rivals)
            self.assertTrue((self.d.indices[rivals] == self.d.indices[p]).all())
            self.assertFalse(self.c.protect[rivals].any())
        with self.assertRaises(AssertionError):
            self.c.sample(dict(data, rank=data['rank'] + 1), np.random.default_rng(33))

    def test_fixed_cost_all_inputs(self):
        m, stats = learn(self.c, self.targets())
        self.assertEqual(set(stats), set(METHODS))
        reference = cut(self.d, 2)
        protected = cut(self.d, 1)
        for arm in MODES[1:]:
            out = self.c.variant(arm, m)
            if arm == 'Cut':
                self.assertEqual((reference != out).nnz, 0)
            self.assertEqual((protected != out.multiply(protected.sign())).nnz, 0)
            self.assertEqual((out != self.d.multiply(out.sign())).nnz, 0)
            np.testing.assert_array_equal(out.getnnz(axis=0), reference.getnnz(axis=0))

    def test_no_choice(self):
        d = sparse.csr_matrix([[3., 2., 1.], [3., 2., 1.]])
        c = Catalog(d, np.ones(2), 1, 2)
        self.assertEqual(len(c.pool), 0)
        self.assertEqual((c.variant('Unit', {}) != cut(d, 2)).nnz, 0)

    def test_compare_to_literal_list_selection(self):
        rng = np.random.default_rng(68)
        a = rng.integers(0, 6, size=(48, 20)).astype(float)
        sem = sparse.csr_matrix(a)
        c = Catalog(sem, rng.integers(0, 5, len(a)), 3, 8)
        self.assertTrue(c.active.any())
        rank = np.argsort(np.argsort(-a, kind='stable'), kind='stable') + 1
        for arm in ('Impact', 'Unit'):
            result = c.variant(arm, {}).toarray()
            true = a * (rank <= 3)
            score = a if arm == 'Impact' else a / np.linalg.norm(a, axis=1)[:, None]
            for j in range(a.shape[1]):
                pool = np.flatnonzero((rank[:, j] > 3) & (a[:, j] > 0.))
                slots = int(((rank[:, j] > 3) & (rank[:, j] <= 8) & (a[:, j] > 0.)).sum())
                top = sorted(pool, key=lambda i: (-score[i, j], rank[i, j], i))[:slots]
                true[top, j] = a[top, j]
            np.testing.assert_array_equal(result, true)

    def test_objective(self):
        rng = np.random.default_rng(679)
        x = rng.normal(size=(72, 4))
        w = rng.normal(size=4)
        a = np.full(len(x), 1. / len(x))
        _, gradient = objective(w, x, a)
        for r, step in enumerate(np.eye(4) * 1.e-5):
            diff = objective(w + step, x, a)[0] - objective(w - step, x, a)[0]
            self.assertAlmostEqual(diff / 2.e-5, gradient[r], places=8)
        weights, stats = train(np.array([[[1.]], [[-1.]]]), np.array([3., 1.]))
        self.assertTrue(0. < weights[0] < np.log(3.))
        self.assertLess(stats['loss'], np.log(2.))
