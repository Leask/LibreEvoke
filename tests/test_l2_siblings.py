"""Sibling contrasts versus explicit missing-zero and index calculations."""

import unittest

import numpy as np
from scipy import sparse

from l2_siblings import HEADS, compile_index, feature_rows, fit, sibling


class SiblingTest(unittest.TestCase):
    def test_missing_means_zero(self):
        mat = sparse.csr_matrix([[2., 1.], [1., 0.], [0., 2.], [3., 3.]])
        _, v, random = sibling(mat, np.array([0, 0, 0, 1]), 8)
        np.testing.assert_allclose(v, [.6, 0., 0., .6, 0., 0.])
        np.testing.assert_array_equal(random[-2:], [0., 0.])

    def test_fit_index_agreement(self):
        rng = np.random.default_rng(8)
        raw = rng.integers(0, 4, (36, 80))
        raw[rng.random(raw.shape) < .85] = 0
        d = sparse.csr_matrix(raw.astype('f4'))
        q = sparse.csr_matrix(rng.random((12, 80)) > .52)
        page = rng.permutation(np.repeat(np.arange(12), 3))
        data = sibling(d, page, 9)
        take = rng.integers(0, 36, 36)
        owner = np.repeat(np.arange(12), 3)
        y = np.tile([0, 1, 0], 12)
        x, z = feature_rows(q, d, owner, take, data)
        for head in HEADS:
            a = z if head == 'Sham' else x
            w, info = fit(np.column_stack((a, a)), y, owner, 10., head)
            self.assertEqual(info['pairs'], 24)
            v, _ = compile_index(d, data, w[:6], head == 'Sham')
            np.testing.assert_array_equal(d.indices, v.indices)
            got = q[owner].multiply(v[take]).sum(1).A1
            np.testing.assert_allclose(got, a @ w[:6], rtol=.0005, atol=1.e-7)
            if head == 'Mix':
                self.assertEqual(len(set(w[:6])), 1)
            if head == 'DF':
                np.testing.assert_array_equal(w[::2], w[1::2])

    def test_scramble_keeps_within_key_distributions(self):
        rng = np.random.default_rng(22)
        d = sparse.csr_matrix(rng.uniform(.5, 1.5, (120, 8)))
        page = np.repeat(np.arange(30), 4)
        band, r, control = sibling(d, page, 30)
        self.assertTrue(np.all(band == 2))
        self.assertGreater(np.mean(r != control), .85)
        for k in range(d.shape[1]):
            mask = d.indices == k
            np.testing.assert_array_equal(np.sort(r[mask]), np.sort(control[mask]))
