"""Unequal grade sizes must still give each product equal weight."""

import unittest

import numpy as np

from l2_order_parts import split


class TestParts(unittest.TestCase):
    def test_identity(self):
        t = np.array([1., 2., 5.])
        y = np.array([1, 1, 2])
        np.testing.assert_allclose(split(t + 3, t, y), [0., 0.])
        np.testing.assert_allclose(split(t + [1, -1, 0], t, y), [0., 1. / 3])
        np.testing.assert_allclose(split(t + [1, 1, -2], t, y), [1., 0.])
