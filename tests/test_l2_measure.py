"""Validate ordering at the tie boundary and floating-point envelope."""

import unittest

import numpy as np

from l2_measure import verify


class TestTopHundred(unittest.TestCase):
    def test_tail_ties(self):
        x = np.ones(128)
        x[125] = 2.
        ids = np.r_[125, np.arange(99)]
        self.assertLess(verify(x, ids, x + 1.e-6), 2.e-6)
        for bad in (np.arange(100), np.r_[ids[:-1], 99], np.r_[ids[:-1], 0], ids[::-1]):
            with self.assertRaises(ValueError):
                verify(x, bad, x)

    def test_drift(self):
        x = -np.arange(103, dtype=float)
        with self.assertRaises(ValueError):
            verify(x, np.arange(100), x + .01)
