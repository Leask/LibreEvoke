"""Synthetic controls for the teacher-only competition bank."""

import unittest

import numpy as np

from l2_bank import centered, pick, residuals, shuffle_indices, validate


class TestBank(unittest.TestCase):
    def test_tie_and_exclusion(self):
        scores = np.zeros((3, 20))
        scores[:, 2:6] = 3.
        ids, ties, zeros = pick(scores, 2, 6, np.random.default_rng(10))
        np.testing.assert_array_equal(ids[:12], [0, 7, 10, 13, 1, 8, 11, 14, 6, 9, 12, 15])
        np.testing.assert_array_equal(ties, [4, 4, 4])
        np.testing.assert_array_equal(zeros, ties)
        validate(ids[None], [(0, 2, 6)], 20)
        for bad in [2, ids[1], -1, 20]:
            ids[0] = bad
            with self.assertRaises(ValueError):
                validate(ids[None], [(0, 2, 6)], 20)

    def test_margin_and_identity(self):
        rng = np.random.default_rng(11)
        z = rng.normal(size=(3, 16))
        t = rng.normal(size=z.shape)
        p = shuffle_indices(3)
        d, r, info = residuals(t, z, p)
        diff = t - z
        pairs = diff[:, None] - diff[:, :, None]
        np.testing.assert_allclose((pairs ** 2).mean(axis=(1, 2)) / 2., (d ** 2).mean(axis=1))
        np.testing.assert_allclose((d ** 2).sum(axis=1), (r ** 2).sum(axis=1))
        np.testing.assert_allclose(d, centered(t) - centered(z))
        np.testing.assert_allclose(r.reshape(-1, 4).mean(axis=1), d.reshape(-1, 4).mean(axis=1))
        self.assertEqual(info['changed'], 3)
        p[0, 0] = p[0, 5]
        with self.assertRaises(ValueError):
            residuals(t, z, p)


if __name__ == '__main__':
    unittest.main()
