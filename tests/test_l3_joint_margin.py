"""Independent small geometry checks; no teacher, corpus or held data."""

import unittest

import numpy as np

from l3_joint_margin import joint


def exact_two(w, d, b, box):
    """A concave lower envelope peaks at a crossing or an endpoint."""
    r = .5 * w[0] * w[1] / sum(w)
    low, high = (w[0] - r, w[0] + r) if box else (0., sum(w))
    slope = d[:, 0] - d[:, 1]
    offset = b + sum(w) * d[:, 1]
    grid = [low, high]
    for i, a in enumerate(slope):
        for j in range(i):
            if a != slope[j]:
                root = (offset[j] - offset[i]) / (a - slope[j])
                if low < root < high:
                    grid.append(root)
    return max(np.min(offset + t * slope) for t in grid)


class Certificates(unittest.TestCase):
    def test_joint_conflict_despite_individual_feasibility(self):
        for box in (True, False):
            result = joint([1., 1.], np.eye(2), [-1.1, -1.1], box=box)
            self.assertGreater(result.individual, 0.)
            self.assertAlmostEqual(result.upper, -.1)
            self.assertAlmostEqual(result.lower, -.1)
            np.testing.assert_allclose(result.mixture, [.5, .5])

    def test_only_width_limit(self):
        args = ([1., 1.], [[1., 0.]], [-1.4])
        self.assertLess(joint(*args, box=True).upper, 0.)
        self.assertGreater(joint(*args, box=False).lower, 0.)

    def test_no_coordinate_can_help(self):
        for box in (False, True):
            result = joint([1.], [[0.], [0.]], [-.5, -.2], box=box)
            self.assertAlmostEqual(result.lower, -.5)
            self.assertAlmostEqual(result.upper, -.5)

    def test_independent_piecewise_solve(self):
        rng = np.random.default_rng(30001)
        for _ in range(64):
            w = rng.uniform(.01, 2., 2)
            d, b = rng.normal(size=(9, 2)), rng.normal(size=9)
            last = -np.inf
            for box in (True, False):
                result = joint(w, d, b, box=box)
                optimum = exact_two(w, d, b, box)
                self.assertAlmostEqual(result.lower, optimum, places=8)
                self.assertAlmostEqual(result.upper, optimum, places=8)
                self.assertGreaterEqual(optimum + 1.e-9, last)
                last = optimum

    def test_column_row_permutation_and_scale(self):
        rng = np.random.default_rng(30002)
        w, d, b = rng.random(64), rng.normal(size=(97, 64)), rng.normal(size=97)
        for box in (True, False):
            a = joint(w, d, b, box=box)
            c = joint(w[::-1], d[::-1, ::-1] * 1.e-5, b[::-1] * 1.e-5, box=box)
            self.assertAlmostEqual(a.upper, c.lower * 1.e5, places=7)
            self.assertAlmostEqual(a.lower, c.upper * 1.e5, places=7)
            self.assertAlmostEqual(a.weights.sum(), w.sum())

    def test_reject_ambiguous_system(self):
        for args in (([1], [], []), ([1], [[1, 2]], [0]), ([0], [[1]], [0]),
                     ([1], [[np.nan]], [0]), ([1], [[1]], [np.inf])):
            with self.assertRaises(ValueError):
                joint(*args, box=True)
