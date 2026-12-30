"""Direct finite differences and support invariants for the document prior."""

import unittest

import numpy as np
from scipy import sparse

from l2_answer_prior import HEADS, TEMP, features, fit, multipliers, objective, pairs, rescale, statistics


class DocumentPriorTest(unittest.TestCase):
    def test_scale_only_sees_fit(self):
        pool = np.arange(60).reshape(10, 6)
        size = np.arange(10) + 1
        take = [0, 0, 2, 3, 6]
        stats = statistics(pool, size, take)
        first = features(pool, size, stats)
        pool[-1] = 99
        size[-1] = 900
        other = statistics(pool, size, np.unique(take))
        for k in stats:
            np.testing.assert_array_equal(stats[k], other[k])
        v = first[np.unique(take)]
        np.testing.assert_allclose(v.mean(0), 0., atol=1.e-13)
        for part in (v[:, :4], v[:, 4:]):
            self.assertAlmostEqual((part ** 2).sum(1).mean(), 1.)

    def test_pair_mass(self):
        labels = np.array([4, 1, 3, 1, 4, 1, 2, 2])
        owner = np.repeat([0, 1], 4)
        base = np.array([0., 1., 1., 2., 2., 1., 0., 0.])
        a, b, w, meta = pairs(labels, base, owner, False)
        self.assertEqual(meta['questions'], 2)
        self.assertEqual(meta['strict'], 10)
        self.assertEqual(meta['excluded'], 7)
        self.assertAlmostEqual(w[owner[a] == 0].sum(), .5)
        np.testing.assert_array_equal(owner[a], owner[b])
        self.assertTrue((labels[a] > labels[b]).all())

    def test_gradient(self):
        rng = np.random.default_rng(21)
        x = rng.normal(size=(10, 6))
        w = rng.normal(size=6)
        y = np.tile([4, 3, 2, 1, 2], 2)
        scale = np.exp(rng.normal(size=10))
        owner = np.repeat([0, 1], 5)
        a, b, mass, _ = pairs(y, scale, owner, False)
        args = x, np.log(scale) / TEMP, a, b, mass
        expected = objective(w, *args)[1]
        for j, d in enumerate(np.eye(len(w)) * 1.e-5):
            g = (objective(w + d, *args)[0] - objective(w - d, *args)[0]) / 2.e-5
            self.assertAlmostEqual(expected[j], g, places=7)
        for name in HEADS:
            weight, info = fit(x, scale, y, owner, name)
            self.assertLess(info['loss'], info['initial'])
            self.assertEqual(len(weight), 4 if name == 'Length' else 6)

    def test_real_postings_and_clamp(self):
        tiny = float(np.nextafter(np.float16(0.), np.float16(1.)))
        d = sparse.csr_matrix(np.array([[1., 3.], [tiny, 0.], [0., 0.]], dtype='f4'))
        f, n = multipliers(np.eye(3), np.array([.2, -2., 8.]))
        self.assertEqual(n, 2)
        got, _ = rescale(d, f)
        np.testing.assert_array_equal(got.indices, d.indices)
        np.testing.assert_array_equal(got.indptr, d.indptr)
        self.assertAlmostEqual(got.data[0], np.exp(.02), delta=.001)
        self.assertEqual(got.data[2], tiny)
        self.assertEqual(d.data[0], 1.)
        self.assertRaises(ValueError, rescale, d, -f)
