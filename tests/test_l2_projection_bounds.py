"""Witness checks independent of the source inputs."""

import itertools
import unittest

import numpy as np

from l2_projection_bounds import ceiling, decide, margins, opportunity, summarize
from l2_projection_ceiling import rivals


class Bounds(unittest.TestCase):
    def test_box_corners_and_simplex(self):
        e = np.eye(4)
        h = e[[0, 0, 1, 1]]
        w = np.array([.15, .2, .25, .4])
        d = np.arange(8).reshape(2, 4) - 2.
        original = d @ w - .6
        values = margins(w, e, h, original, d, original, True)
        choices = np.array(list(itertools.product([-.25, .25], repeat=4)))
        changed = w * (1. + choices - (choices @ w)[:, None])
        np.testing.assert_allclose(values[:, 1], np.max(d @ changed.T, axis=1) - .6)
        np.testing.assert_allclose(values[:, 2], d.max(1) - .6)
        self.assertTrue(np.all(values[:, 0] < values[:, 1]))

    def test_no_semantic_leverage(self):
        e = np.eye(3)
        h = e[[0, 0, 0]]
        old = np.array([-.4])
        result = margins(np.ones(3), e, h, old, np.ones((1, 3)), old, True)
        np.testing.assert_allclose(result, -.4)

    def test_censor_and_assign(self):
        limits = ceiling(np.array([[0, 0, 0], [0, 0, 0], [100, 11, 1]]))
        self.assertAlmostEqual(limits[2, 0], 1.)
        self.assertAlmostEqual(limits[0, 1], 2. / 3.)
        self.assertAlmostEqual(limits[1, 1], 1.)
        self.assertLess(limits[1, 0], 1.)

    def test_rivals_exclude_positives(self):
        ids = rivals(np.zeros(105), [0, 2, 5])
        self.assertEqual(len(np.unique(ids)), 100)
        self.assertFalse(set(ids) & {0, 2, 5})
        self.assertEqual(ids.max(), 102)

    def test_borderline_not_repaired(self):
        row = opportunity(np.array([-1., -2., 0.]), np.array([1., -1., 1.]), np.ones(3),
                          np.array([[1., 2., 3.], [-1., 0., 1.], [1., 1., 1.]]))
        np.testing.assert_array_equal(row, [2, 1, 1, 1, 2, 1, 0, 0])
        result = decide(summarize(np.stack([row, row * 0])))
        self.assertTrue(result['fraction']['Spectral'])
        self.assertFalse(result['macro']['Box'])


if __name__ == '__main__':
    unittest.main()
