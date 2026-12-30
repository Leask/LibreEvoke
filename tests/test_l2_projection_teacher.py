"""No IO or GPU work: training-side identity and cache joins."""

import unittest

import numpy as np

from l2_projection_teacher import dedup, prefix_guard


class CacheTest(unittest.TestCase):
    def test_first_match(self):
        x, rows = dedup(['a', 'b', 'a'], ['a', 'b', 'c', 'd', 'b', 'c'])
        self.assertEqual(x, ['c', 'd'])
        np.testing.assert_array_equal(rows, [0, 1, 3, 4, 1, 3])

    def test_order(self):
        old = ['old', 'dup']
        new = ['different', 'dup', 'different', 'new']
        x, rows = dedup(old, new)
        self.assertEqual([(old + x)[j] for j in rows], new)

    def test_held(self):
        data = dict(docid=np.arange(5), take=np.arange(5), owner=np.arange(5))
        fold = np.arange(5)
        sides = np.array([np.flatnonzero(fold != k) for k in fold])
        selected = np.arange(5, 10)[:, None, None] * np.ones((5, 4, 1), int)
        texts = {j: str(j) for j in range(10)}
        texts[5] = texts[0]
        prefix_guard(texts, data, fold, selected, sides)
        texts[6] = texts[0]
        with self.assertRaisesRegex(Exception, 'Shared teacher input'):
            prefix_guard(texts, data, fold, selected, sides)

    def test_no_novel(self):
        x, rows = dedup(['one', 'two'], ['two', 'two'])
        self.assertFalse(x)
        np.testing.assert_array_equal(rows, [1, 1])
