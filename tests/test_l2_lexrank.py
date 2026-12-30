"""Boundary ties and dropped positives."""

import unittest

import numpy as np

from l2_lexrank import assess


class RankTests(unittest.TestCase):
    def test_tie_crosses_boundary(self):
        scores = np.r_[np.full(98, 2.), np.ones(4), 0.]
        table = assess(scores, scores > 0., [98, 102])
        np.testing.assert_allclose(table, [0., .25])

    def test_tie_width_cannot_be_shortened(self):
        scores = np.ones(110)
        mask = np.arange(110) < 101
        with self.assertRaises(ValueError):
            assess(scores, mask, [0])

    def test_censored_head(self):
        scores = np.arange(130.)
        mask = scores > 29.
        np.testing.assert_allclose(assess(scores, mask, [2]), [0., 0.])
