"""Real frontier solves on tiny synthetic postings, no development data."""

import copy
import json
import unittest

import numpy as np

from l3_paired import paired, panel
from test_l3_frontier import run, toy


def trial(positive, rival, unknown=()):
    cols = positive + [(0., 0., rival)] + list(unknown)
    n = len(positive)
    topic = toy(cols, list(range(n)), [n])
    teacher = np.zeros(128)
    teacher[:n] = np.arange(n, 0, -1)
    # Identical LPs share an object in memory, but not in topics.jsonl.
    return json.loads(json.dumps(run(topic, teacher), allow_nan=False))


def one(view, name, mass):
    return view == {key: mass if key == name else 0. for key in view}


class Paired(unittest.TestCase):
    def test_overlap_not_an_extra_cause(self):
        item = trial([(0, 0, 0)], 1.)
        for k in (10, 100):
            overlap, route, pressure = panel(item, k)
            self.assertTrue(one(overlap, 'miss_blocked', 1.))
            self.assertTrue(one(route, 'miss', 1.))
            self.assertTrue(one(pressure, 'already_blocked', 1.))

    def test_personal_pressure_only_after_adding_unjudged(self):
        for rival, category in [(2.1, 'added_block'), (1.8, 'stays_open'), (2., 'unresolved')]:
            item = trial([(1., 0, 0)], 1.7, [(0, 0, rival)])
            mass, = item['10']['Token']['change']
            self.assertGreater(mass, 0.)
            overlap, route, pressure = panel(item, 10)
            self.assertTrue(one(overlap, 'hit_other', mass))
            self.assertTrue(one(route, 'box_only', mass))
            self.assertTrue(one(pressure, category, mass))

    def test_joint_conflict_is_not_personal(self):
        item = trial([(1., 0, 0), (0, 1., 0)], 1.1)
        mass = sum(item['10']['Token']['change'])
        _, route, pressure = panel(item, 10)
        self.assertGreater(mass, .1)
        self.assertTrue(one(route, 'shared_conflict', mass))
        self.assertTrue(one(pressure, 'no_extension', mass))

    def test_sibling_cannot_be_blamed(self):
        item = trial([(1., 0, 0), (0, 0, .25)], 1.1)
        a, b = item['10']['Token']['change']
        _, route, _ = panel(item, 10)
        self.assertGreater(min(a, b), 0.)
        self.assertEqual(route['sibling_or_unclear'], a)
        self.assertEqual(route['hit_blocked'], b)
        self.assertEqual(route['shared_conflict'], 0.)

    def test_unjudged_only_is_not_human(self):
        item = trial([(1., 0, 0)], .5, [(0, 0, 3.)])
        mass, = item['10']['Token']['change']
        _, route, pressure = panel(item, 10)
        self.assertGreater(mass, 0.)
        self.assertTrue(one(route, 'no_judged_rival', mass))
        self.assertTrue(one(pressure, 'unpaired', mass))

    def test_other_target_only_does_not_count_as_new_pressure(self):
        item = trial([(1., 0, .3), (1., 0, 0)], 1.4, [(0., 0., 1.2)])
        a, b = item['10']['Token']['change']
        self.assertGreater(min(a, b), 0.)
        _, route, pressure = panel(item, 10)
        self.assertEqual(route['box_union'], a)
        self.assertEqual(route['box_only'], b)
        self.assertEqual(pressure['no_extension'], a)
        self.assertEqual(pressure['stays_open'], b)

    def test_both_joint_cases_open(self):
        item = trial([(1., 0, .15), (1., 0, 0)], 1.2, [(0., 0., 1.1)])
        a, b = item['10']['Token']['change']
        self.assertGreater(min(a, b), 0.)
        _, route, _ = panel(item, 10)
        self.assertTrue(one(route, 'joint_open', a + b))

    def test_borderline_is_not_a_certificate(self):
        item = trial([(1., 0, 0)], 2.)
        mass, = item['10']['Token']['change']
        _, route, pressure = panel(item, 10)
        self.assertTrue(one(route, 'unresolved', mass))
        self.assertTrue(one(pressure, 'unresolved', mass))

    def test_same_draws_group_duplicates_and_empty_denominator(self):
        items = [trial([(0, 0, 0)], 1.), trial([(0, 0, .25)], 1.),
                 trial([(1., 0, 0)], 1.1), trial([(1., 0, 0)], .5)]
        groups = np.array([0, 0, 1, 2])
        for i, record in enumerate(items):
            record.update(topic=i, group=int(groups[i]))
        draws = np.array([[0, 0, 1], [1, 2, 1], [2, 2, 2], [2, 1, 0]])
        out = paired(items, groups, draws, 10)
        json.dumps(out, allow_nan=False)
        route = out['route']
        self.assertEqual((route['draws'], route['excluded']), (3, 1))
        gap = 1. - 1. / np.log2(3.)
        self.assertAlmostEqual(route['categories']['miss']['share'], 1. / (1. + 2. * gap))
        diff = [(2. - 2. * gap) / (2. + 3. * gap), 0., (1. - gap) / (1. + 2. * gap)]
        np.testing.assert_allclose(route['share_difference_ci']['miss_minus_hit_blocked'],
                                   np.quantile(diff, [.025, .975]), atol=1.e-12)
        with self.assertRaises(ValueError):
            paired(items[::-1], groups, draws, 10)
        with self.assertRaises(ValueError):
            paired(items, groups[::-1], draws, 10)
        for item in items:
            item['10'] = items[-1]['10']
        zero = paired(items, groups, draws, 10)['route']
        self.assertEqual(zero['excluded'], 4)
        self.assertIsNone(zero['share_difference_ci']['miss_minus_hit_blocked'])

    def test_bad_ledger(self):
        item = trial([(1., 0, 0)], 1.7)
        for case in ('active', 'children', 'pairs'):
            bad = copy.deepcopy(item)
            bad['10']['Token']['systems']['all'][case].clear()
            with self.assertRaises(ValueError):
                panel(bad, 10)
        human = item['10']['Token']['systems']['judged']
        human['children']['0']['Simplex']['status'] = 'joint'
        with self.assertRaises(ArithmeticError):
            panel(item, 10)
