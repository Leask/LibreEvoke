"""Attribution mass is not a count of pairs or a deployable gain."""

import json
import unittest

import numpy as np

from l3_attribution import cause, clustered, report, shares
from test_l3_frontier import run, toy


class Attribution(unittest.TestCase):
    def test_secondary_does_not_drive_repair(self):
        t = toy([(1, 1, 0), (1, 0, 0), (0, 0, .25)], [0, 1], [2])
        d = np.zeros(128)
        d[:2] = [1., 2.]
        row = run(t, d)
        result = report([row], np.array([0]), np.array([[0]]), 10, 'Token')
        json.dumps(result, sort_keys=True, allow_nan=False)
        self.assertGreater(result['opportunity']['mean'], 0.)
        self.assertAlmostEqual(result['net']['mean'], 0.)
        for name in ('all_Box', 'judged_Simplex'):
            self.assertEqual(result[name]['categories']['no_rival']['share'], 1.)
            self.assertEqual(result[name]['feasible_topics'], 0)
        other = report([row], np.array([0]), np.array([[0]]), 10, 'Hybrid')
        self.assertNotIn('all_Box', other)

    def test_label_is_positive_specific(self):
        cell = dict(active=[1, 2], cases={'Box': dict(status='joint')},
                    children={'1': {'Box': dict(status='feasible')},
                              '2': {'Box': dict(status='feasible')}})
        self.assertEqual(cause(cell, 'Box', 3, 0., 0), 'no_rival')
        self.assertEqual(cause(cell, 'Box', 1, 0., 0), 'between')
        cell['children']['2']['Box']['status'] = 'single'
        self.assertEqual(cause(cell, 'Box', 1, 0., 0), 'other_conflict')
        self.assertEqual(cause(cell, 'Box', 2, 0., 0), 'single')

    def test_full_scan_conditions_not_pooled(self):
        t = toy([(0, 0, 2.), (0, 1., 1.1), (1., 0, .9)] + [(0, 0, 3.)] * 9, [0], [1])
        dense = np.full(128, -1.)
        dense[0] = 1.
        row = run(t, dense)
        result = report([row], np.array([0]), np.array([[0]]), 10, 'Token')
        data = result['judged_Box']
        self.assertEqual(data['categories']['flat']['share'], 1.)
        self.assertEqual(data['conditional_mean']['arrivals'], 1.)
        self.assertEqual(data['conditional_mean']['ndcg'], 0.)
        self.assertEqual(result['support']['categories']['lexical']['share'], 1.)

    def test_missing_mass_never_resampled(self):
        group = np.array([0, 0, 1])
        draws = np.array([[0, 0], [0, 1], [1, 1]])
        value = clustered(np.array([[0.], [2.], [4.]]), group, draws)
        np.testing.assert_allclose(value[:, 0], [1., 2., 4.])
        result = shares([[1., 0.], [1., 2.], [0., 0.]], group, draws, ('a', 'b'))
        self.assertEqual(result['draws'], 2)
        self.assertEqual(result['excluded'], 1)
        self.assertEqual(result['share_difference_ci']['a_minus_b'], [0., 0.])
        absent = shares([[0.]] * 3, group, draws, ('none',))
        self.assertIsNone(absent['categories']['none']['share'])
        self.assertIsNone(absent['categories']['none']['ci'])
        with self.assertRaises(ValueError):
            clustered(np.ones((3, 1)), group, draws + 1)
