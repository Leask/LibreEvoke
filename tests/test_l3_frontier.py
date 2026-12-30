"""End-to-end distinction between pair, shared and full-corpus outcomes."""

import unittest

import numpy as np
from scipy import sparse

from l3_challenges import Challenges, boundary
from l3_frontier import Topic, audit, classify, rank, systems
from l3_joint_margin import joint


def toy(columns, pos, neg):
    x = np.zeros((3, 128))
    x[:, :len(columns)] = np.array(columns).T
    return Topic(sparse.csr_matrix(x), np.ones(3), np.ones(2),
                 np.array(pos + neg), np.array([3] * len(pos) + [1] * len(neg)))


def run(topic, teacher):
    slots = np.arange(len(teacher))
    saved = {}
    for key, scores in [('WeMM', teacher), ('WeMM_BM25', teacher + topic.lex),
                        ('Token', topic.old), ('Hybrid', topic.old)]:
        v = rank(scores, topic.ids, topic.grades, positive_only=key in ('Token', 'Hybrid'))
        saved[key] = np.insert(v, 2, 0.)
    return audit(topic, teacher, 1., saved, slots, slots < 0, slots < 0)


class Audit(unittest.TestCase):
    def test_protected_not_repaired(self):
        t = toy([(1, 1, 0), (1, 0, 0), (0, 0, .25)], [0, 1], [2])
        teacher = np.zeros(128)
        teacher[:2] = [1., 2.]
        result = run(t, teacher)['10']['Token']
        self.assertAlmostEqual(sum(result['change']), 0.)
        self.assertGreater(result['change'][1], 0.)
        self.assertEqual(result['systems']['all']['active'], [])
        self.assertEqual(result['systems']['protect']['cases']['Box']['status'], 'feasible')

    def test_human_possible_teacher_conflict(self):
        t = toy([(0, 1, 0), (0, 0, .8), (1, 0, 0), (0, 0, 1.1),
                 (0, 1, 0), (0, 0, 1.1)], [0, 2, 4], [1, 3])
        c = Challenges(t.ids[:3], np.ones(3), np.array([[2, 3]]),
                       np.array([[4, 5]]), np.array([[0, 1]]))
        sets = systems(t, c, {})
        for family in ('Box', 'Simplex'):
            self.assertAlmostEqual(sets['judged']['cases'][family]['lower'], .05)
            both = sets['all']
            self.assertEqual(both['cases'][family]['status'], 'joint')
            self.assertAlmostEqual(both['cases'][family]['upper'], -.1)
            for own in both['children'].values():
                self.assertEqual(own[family]['status'], 'feasible')

    def test_fragile_protection(self):
        t = toy([(0, 0, 5.e-9), (0, 0, 0)], [0], [1])
        c = boundary(t.old, t.old, t.ids, t.grades, 10)
        outcome = systems(t, c, {})['protect']
        self.assertEqual(outcome['pairs'], [[0, 1]])
        self.assertEqual(outcome['cases']['Simplex']['status'], 'unresolved')

    def test_cancellation_is_not_blocked(self):
        for box in (True, False):
            for n in range(3):
                w = np.roll([1., 2. ** -53, 2. ** -53], n)
                result = joint(w, [[2. ** 29] * 3], [-(2. ** 29 + 2. ** -23)], box=box)
                self.assertEqual(classify(result), 'unresolved')

    def test_replacement_rival_at_both_cutoffs(self):
        for k in (10, 100):
            t = toy([(0, 0, 2.), (0, 1., 1.1), (1., 0, .9)] + [(0, 0, 3.)] * (k - 1), [0], [1])
            dense = np.full(128, -1.)
            dense[0] = 1.
            row = run(t, dense)[str(k)]['Token']
            self.assertEqual(row['judged'], [[0, 1]])
            res = row['systems']['judged']['cases']['Box']
            self.assertEqual(res['status'], 'feasible')
            self.assertEqual(res['rescan'][str(k)]['above'], [1])
            self.assertEqual(res['rescan'][str(k)]['credits'], [0.])

    def test_reject_bad_baseline(self):
        t = toy([(0, 1, 0), (0, 0, .25)], [0], [1])
        with self.assertRaises(AssertionError):
            audit(t, t.old, 1., {'Token': np.zeros(4)}, np.arange(128),
                  np.zeros(128, bool), np.zeros(128, bool))
