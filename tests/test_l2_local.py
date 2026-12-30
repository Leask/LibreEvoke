"""Teacher-independent ranking influence and adverse effects."""

import unittest

import numpy as np

from l2_local import edges, measure, trade
from l2_metrics import one


class LocalTest(unittest.TestCase):
    def test_exhaustive_swap(self):
        rng = np.random.default_rng(22171)
        for _ in range(25):
            z = rng.integers(0, 10, 18).astype(float)
            y = rng.integers(0, 4, len(z))
            hi, lo, weight, _ = edges(z, y)
            for i, j, w in zip(hi, lo, weight):
                x = z.copy()
                x[i], x[j] = x[j], x[i]
                self.assertAlmostEqual(w, abs(one(x, y)[0] - one(z, y)[0]))

    def test_ties_tail_and_distance(self):
        y = np.arange(14) % 4
        z = -np.arange(14, dtype=float)
        z[0] = z[1]
        hi, lo, w, tied = edges(z, y)
        self.assertEqual(tied, 1)
        self.assertTrue((w > 0).all())
        self.assertTrue((np.minimum(hi, lo) < 10).all())
        self.assertNotIn((3, 8), list(zip(hi, lo)))

    def test_teacher_tie_keeps_order(self):
        z, y = np.array([1., 0.]), np.array([0, 3])
        hit = trade(z, y, z * 0, *edges(z, y)[:3])
        np.testing.assert_allclose(hit, [0., 0., 1., 0., 0.])

    def test_repair_not_a_net_win(self):
        z = np.tile([1., 0.], 4)
        y = np.array([0, 3, 3, 0, 3, 0, 1, 1])
        other = dict(teacher=-z, blank=z)
        result, rows = measure(z, other, y, np.full(4, 2))
        self.assertEqual(result['error_lists'], 1)
        self.assertEqual(result['eligible'], 3)
        self.assertEqual(result['metrics']['teacher']['conditional'], 1.)
        self.assertAlmostEqual(result['metrics']['teacher']['net']['mean'], -1 / 3)
        self.assertLess(result['metrics']['teacher']['single_swap']['mean'], 0.)
        self.assertFalse(result['local_gate'])
        np.testing.assert_array_equal(rows, measure(z, dict(teacher=z, blank=-z), y, np.full(4, 2))[1])

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            edges(np.array([1.]), np.array([4]))
        with self.assertRaises(ValueError):
            measure(np.zeros(2), {}, np.zeros(2), np.array([2]))


if __name__ == '__main__':
    unittest.main()
