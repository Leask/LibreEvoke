"""Synthetic checks for the L2.35 information split."""

import unittest

import numpy as np

from l2_depth_ties import ordered, split


class TestDepthTies(unittest.TestCase):
    def test_primary_then_tie_with_ties(self):
        r = np.array([1., 0., 0., 0.])
        v = np.array([10., 1., 2., 2.])
        np.testing.assert_array_equal(ordered(r, v), [-2, -1, 0, 0])

    def test_invisible_when_all_above(self):
        a = dict(sizes=np.array([2]), grade=np.array([3, 0]),
                 Weight=np.array([0., 1.]), WeMM=np.array([1., 0.]),
                 Weight_rank=np.zeros(2), WeMM_rank=np.zeros(2))
        t = split(a)
        self.assertEqual(t['observable']['mean'], 0.)
        self.assertEqual(t['top_ties']['mean'], t['total']['mean'])
        self.assertGreater(t['total']['mean'], 0.)
        a['WeMM_rank'] = np.array([0., 1.])
        t = split(a)
        self.assertEqual(t['observable']['mean'], t['total']['mean'])
        a['WeMM_rank'] = np.array([1., 0.])
        with self.assertRaises(ValueError):
            split(a)
