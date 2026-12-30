"""Comparison strata, missing labels, paired clustering and fail-closed gates."""

import unittest

import numpy as np

from l2_sw_evaluate import FIELDS, NAMES, analyze, measure, verify_cost


class RetrievalTest(unittest.TestCase):
    def test_opponents(self):
        s = np.array([2., 5., 3., 1.])
        page = np.array([1, 2, 1, 3])
        g = [(0, 1), (1, 1), (2, 0), (3, 0)]
        a = measure(s, g, page, True)
        self.assertEqual(a[3:].tolist(), [.75, 0., 1.])
        self.assertEqual(measure(s, [], page, True).tolist(), [0., 0., 0., -1., -1., -1.])
        self.assertEqual(measure(s, [(1, 0)], page, True)[1], 0.)

    def test_duplicated_question(self):
        groups = list(range(320)) + [0, 0]
        x = {k: np.full((len(groups), len(FIELDS)), .3) for k in NAMES}
        x['Sibling'][:, 0] += .01
        result = analyze(x, groups)
        self.assertTrue(result['summary']['advance'])
        self.assertEqual(result['summary']['groups'], 320)
        x['DF'][:, 0] += .01
        self.assertFalse(analyze(x, groups)['summary']['advance'])
        cost = dict.fromkeys(NAMES, [9, 7])
        cost['Sibling'] = [10, 6]
        self.assertRaises(AssertionError, verify_cost, cost)
