"""Checks for subspace conditioning and pilot-vs-rest measurement."""

import unittest

import numpy as np

from l2_basis import factors, PERM_SEED, summaries


class TestBasis(unittest.TestCase):
    def test_projection(self):
        rng = np.random.default_rng(PERM_SEED)
        g = np.diag(np.arange(1., 21.))
        a = rng.normal(size=(4, 20))
        arms, probe = factors(g, a, rng)
        self.assertAlmostEqual(probe['energy']['Align'], sum(i**2 for i in range(17, 21)) / (g**2).sum())
        for item in arms.values():
            np.testing.assert_allclose(item @ item.T, a @ a.T, rtol=1.e-6, atol=1.e-6)
        self.assertFalse(np.array_equal(*arms.values()))

    def test_degenerate(self):
        rng = np.random.default_rng(PERM_SEED)
        for g in (np.zeros((5, 9)), np.full((5, 9), np.inf), np.ones((5, 9))):
            with self.assertRaises(ValueError):
                factors(g, rng.normal(size=(4, 9)), rng)

    def test_no_pilot_spill(self):
        rows = [(i, i * 3, i * 3 + 2) for i in range(199)]
        y = np.tile([1, 0, 3], 199)
        zero = np.tile([0., 1.], 199)
        z = zero.copy()
        z[:64] *= -1.
        result = summaries(rows, y, zero, z)
        self.assertEqual(result['rest']['lists'], 167)
        self.assertEqual(result['rest']['accuracy'], 0.)
        self.assertEqual(result['pilot']['accuracy'], 1.)
        self.assertAlmostEqual(result['all']['accuracy'], 32 / 199)


if __name__ == '__main__':
    unittest.main()
