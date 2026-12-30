"""Synthetic checks for the excluded-query alignment audit."""

import unittest

import numpy as np

from l2_projection_link import check_folds, compare


class LinkTest(unittest.TestCase):
    def test_hidden_positive_offset(self):
        teacher = np.tile(np.r_[50., np.arange(32)], (4, 1))
        shifted = teacher.copy()
        shifted[:, 0] -= 100.
        scores = np.stack((teacher, shifted, -teacher, teacher * 0.))
        values, ties, wins = compare(teacher, scores, 1)
        np.testing.assert_allclose(values, [[1, 1, 1, 1], [1, 1, 0, 0],
                                            [0, 0, 0, 0], [.5, .5, .5, .5]])
        np.testing.assert_array_equal(ties, np.zeros(4))
        self.assertEqual(wins, [1., 1.])

    def test_unjudged_can_win(self):
        teacher = np.tile(np.r_[-10., 8., np.arange(32)], (4, 1))
        values, ties, wins = compare(teacher, teacher[None], 2)
        np.testing.assert_allclose(values, np.ones((1, 4)))
        np.testing.assert_array_equal(ties, [0, 0, 4, 0])
        np.testing.assert_allclose(wins, [8. / 31., 0.])

    def test_equal_weight_per_slate(self):
        teacher = np.tile(np.r_[40., np.arange(32)], (4, 1))
        teacher[0, 1:16] = 40.
        scores = teacher.copy()
        scores[0, 0] = -1.
        values, ties, _ = compare(teacher, scores[None], 1)
        self.assertEqual(ties[2], 15)
        self.assertEqual(values[0, 2], .75)

    def test_undefined(self):
        with self.assertRaises(ValueError):
            compare(np.ones((4, 33)), np.ones((1, 4, 33)), 1)

    def test_off_fold(self):
        fold = np.array([0, 1, 2, 3, 4, 4])
        sides = np.stack([np.delete(np.arange(5), k) for k in fold])
        check_folds(fold, fold, sides)
        with self.assertRaises(ValueError):
            check_folds(fold, np.zeros_like(fold), sides)
        sides[0, 0] = 0
        with self.assertRaises(AssertionError):
            check_folds(fold, fold, sides)
