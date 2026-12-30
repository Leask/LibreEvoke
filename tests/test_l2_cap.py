"""Independent checks for static caps and omitted constants."""

import unittest

import numpy as np
from scipy import sparse

from l2_cap import ceiling, prune, retain


class CapTest(unittest.TestCase):
    def test_ceiling(self):
        df = np.array([20, 1, 4, 9, 50], dtype=np.int32)
        qf = np.array([8, 3, 9, 4, 0], dtype=np.int32)
        result = ceiling(df, qf)
        want = max(i for i in range(51) if 2 * np.minimum(df, i) @ qf <= df @ qf)
        self.assertEqual(result['cap'], want)
        with self.assertRaises(ValueError):
            ceiling(df, qf * 0)

    def test_boundary_ties(self):
        v = np.array([1., 3., 5., 3.])
        np.testing.assert_array_equal(retain(v, 2), [False, False, True, False])
        np.testing.assert_array_equal(retain(v, 3), [False, True, True, True])

    def test_implicit_zeros_and_error(self):
        x = np.array([[1., 0., 4.], [2., 0., 2.], [0., 1., 2.], [4., 0., 1.]])
        h, b, bias, info = prune(sparse.csr_matrix(x), 2)
        self.assertEqual(bias[0], .5)
        np.testing.assert_array_equal(h.toarray() > 0, b.toarray() > 0)
        self.assertAlmostEqual(info['hard_sse'], np.square(h.toarray() - x).sum())
        self.assertAlmostEqual(info['implicit_sse'], np.square(b.toarray() + bias - x).sum())
        q = np.array([2., 1., .7])
        ranking = b @ q
        restored = (b.toarray() + bias) @ q
        np.testing.assert_allclose(restored - ranking, bias @ q)
        np.testing.assert_array_equal(np.argsort(ranking), np.argsort(restored))

    def test_unchanged_and_empty(self):
        x = sparse.csr_matrix(np.ones((3, 2)))
        h, b, _, info = prune(x, 4)
        self.assertEqual(info['empty'], 0)
        self.assertEqual((h != b).nnz, 0)
        _, _, _, stats = prune(x, 1)
        self.assertEqual(stats['empty'], 3)


if __name__ == '__main__':
    unittest.main()
