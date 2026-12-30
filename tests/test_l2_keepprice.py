import unittest

import numpy as np
from scipy import sparse
import torch

from l2_keepprice import feature_set, fit, keep, permute, predict, select, standard
from l2_keepprice_run import masks


class Price(unittest.TestCase):
    def test_fill(self):
        keepers = keep(np.array([4., 3., 2., -1.]), np.array([0, 9, 3, 2]), 5)
        self.assertEqual(keepers.tolist(), [False, False, True, True])
        self.assertEqual(keep(np.ones(3), np.ones(3), 2).tolist(), [True, True, False])

    def test_gather_and_semantic(self):
        q = sparse.csr_matrix([[2., 1.]])
        doc = sparse.csc_matrix([[1., 1.], [0., 1.]])
        win = sparse.csr_matrix([[1, 1]])
        items = feature_set(q, doc, q, doc, win, .1, [0])
        x, df, impact, n = items[0]
        self.assertEqual(n, 2)
        self.assertEqual(df.tolist(), [1, 2, 1, 2])
        self.assertTrue((x[:2, 10] > 0).all())
        np.testing.assert_allclose(impact, [2., 1., .2, .1])
        self.assertEqual(select(items[0], 'SemanticCap').tolist(), [True, True, False, False])
        self.assertEqual(next(masks(items, 'BM25', {})).tolist(), [False, False, True, True])
        self.assertTrue(np.isfinite(standard(items)[0].numpy()).all())

    def test_permutations_preserve_channels(self):
        target = np.arange(50)
        z = permute(target, np.array([25, 25]), [8, 10])
        for lo, hi in [(0, 8), (8, 25), (25, 35), (35, 50)]:
            np.testing.assert_equal(np.sort(z[lo:hi]), target[lo:hi])
        self.assertFalse(np.array_equal(target, z))

    def test_reproducible_fit(self):
        x = torch.tensor([[1.], [-1.], [0.], [3.]])
        y = np.array([.01, -.01, 0., .02])
        a, _ = fit(x, y, np.array([2, 2]))
        b, _ = fit(x, y, np.array([2, 2]))
        np.testing.assert_equal(predict(a, x), predict(b, x))
