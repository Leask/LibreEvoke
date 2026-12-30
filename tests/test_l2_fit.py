"""Pair movement and immutable exposure plan."""

import unittest

import numpy as np

from l2_fit import gates, panel, panels, schedule


class FitTest(unittest.TestCase):
    def test_motion_and_ties(self):
        y = np.array([3, 0, 1, 1, 1, 1, 0, 3])
        a = np.array([0., 0., 3., 4., 2., 1., 2., 3.])
        b = np.array([1., 0., 0., 1., 2., 3., 1., 0.])
        p = panel(a, b, y, np.array([2, 4, 2]))
        self.assertEqual(p['fixed'], .25)
        self.assertEqual(p['broken'], .5)
        self.assertEqual(p['accuracy'], .5)
        self.assertEqual(p['strict_lists'], 2)
        self.assertEqual(p['lists'], 3)
        with self.assertRaises(ValueError):
            panel(a, b, y * 0, np.array([2, 4, 2]))

    def test_replay(self):
        rows = [(i, 3 * i, 3 * i + 3) for i in range(199)]
        y = np.tile([1, 3, 0], 199)
        for name, size in [('Four', 4), ('Twenty', 20), ('Shuffle', 20)]:
            plan, target, changed = schedule(rows, y, name)
            self.assertEqual(plan, rows[:size] * (200 // size))
            self.assertEqual(changed > 0, name == 'Shuffle')
            np.testing.assert_array_equal(y[60:], target[60:])
            self.assertTrue(np.array_equal(np.sort(target.reshape(-1, 3), axis=1),
                                           np.tile([0, 1, 3], (199, 1))))
        z = list(y.reshape(-1, 3))
        ref = panels(rows, y, z, z)
        self.assertEqual(ref['rest']['lists'], 179)
        self.assertEqual(ref['next']['lists'], 16)
        self.assertEqual(ref['twenty']['accuracy'], 1.)
        data = {k: ref for k in ('zero', 'Twenty', 'Shuffle', 'Four')}
        self.assertFalse(gates(data)['twenty'])
        with self.assertRaises(ValueError):
            schedule(rows[:-1], y, 'Four')


if __name__ == '__main__':
    unittest.main()
