import unittest

import numpy as np

from l2_conflict import decompose, evaluate, summarize


class ConflictTest(unittest.TestCase):
    def test_ties_and_loss(self):
        b = np.array([1., 1., 0., -1.])
        row = decompose(b, -np.ones_like(b), np.array([2., -2., 0., 2.]))
        self.assertEqual(row['loss'], .625)
        self.assertEqual(row['all_right_damage'], .25)
        self.assertEqual(row['all_tie_damage'], .125)
        self.assertEqual(row['all_wrong_damage'], .25)
        self.assertEqual(row['close_net'], .125)

    def test_pair_then_query(self):
        data = dict(sizes=np.array([2, 3]), grade=np.array([1, 0, 2, 1, 0]),
                    zero_local=np.array([1., 0., 0., 1., 2.]), zero_strict=np.array([1., 0.]),
                    arm_local=np.array([0., 1., 2., 1., 0.]), arm_strict=np.array([0., 1.]),
                    teacher_mix_local=np.array([1., 0., 2., 1., 0.]))
        n, rows = evaluate(data, 'arm')
        self.assertEqual(n, 4)
        self.assertEqual(summarize(rows)['loss'], 0.)
        self.assertEqual(summarize(rows)['all_right_share'], 1.)
        data['arm_strict'][1] = 0.
        with self.assertRaises(ValueError):
            evaluate(data, 'arm')

    def test_bad_shape(self):
        with self.assertRaises(ValueError):
            decompose(np.ones(3), np.ones(2), np.ones(3))
