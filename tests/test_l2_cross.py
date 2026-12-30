import unittest

import numpy as np

from l2_cross import assess, center, plan, shuffled, switches


class Cross(unittest.TestCase):
    def setUp(self):
        self.top = np.tile(np.arange(8, 24), (4, 1))
        self.lex = np.ones_like(self.top, dtype=bool)
        self.blocks = np.array([[0, 2], [2, 4], [4, 6], [6, 8]])

    def test_no_reuse(self):
        rows = plan(self.top, self.lex, self.blocks, 40, 2)
        np.testing.assert_array_equal(rows['local'][:, 2:].ravel(), np.arange(8, 24))
        for arm in rows.values():
            self.assertEqual(np.unique(arm[:, 2:]).size, 16)
            for row in arm:
                for a, b in self.blocks[row[:2]]:
                    self.assertFalse(((row[2:] >= a) & (row[2:] < b)).any())

    def test_lexical_in_picked_set(self):
        self.lex[2, :8] = False
        layout = plan(self.top, self.lex, self.blocks, 40, 2)['local']
        np.testing.assert_array_equal(layout[:, 1], [3, 2])
        self.lex[:] = False
        self.assertEqual(plan(self.top, self.lex, self.blocks, 40, 2)['local'].shape, (0, 10))

    def test_bad_block(self):
        self.top[2, -1] = 4
        with self.assertRaises(ValueError):
            plan(self.top, self.lex, self.blocks, 40, 2)

    def test_offsets_and_shuffle(self):
        rng = np.random.default_rng(57)
        x = rng.normal(size=(6, 2, 8))
        r = center(x)
        np.testing.assert_allclose(r, center(x + rng.normal(size=(6, 2, 1))
                                             + rng.normal(size=(6, 1, 8))))
        np.testing.assert_array_equal(np.sort(shuffled(r)), np.sort(r))

    def test_switch(self):
        t = np.zeros((1, 2, 8))
        t[0, :, 1] = [.01, -.01]
        flags = np.zeros((1, 8), dtype=bool)
        self.assertEqual(switches(t, t, flags)['misses'][0], 0)
        flags[0, 1] = True
        row = switches(t, t * 0, flags)
        self.assertEqual((row['misses'][0], row['cold'][0], row['student_ties'][0]), (7, 0, 56))
        self.assertEqual(switches(.99 * t, t * 0, flags)['clear'][0], 0)

    def test_no_support_is_not_a_pass(self):
        for n in [0, 120]:
            t = np.zeros((n, 2, 8))
            row = dict(r=center(t), **switches(t, t, np.zeros((n, 8), dtype=bool)))
            report = assess(dict(local=row, uniform=row), np.ones(n, dtype=bool))
            self.assertFalse(report['advance'])
            self.assertFalse(report['checks']['concentration'])
