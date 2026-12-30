"""Prefix identity, slot assignment and corruption guards."""

import unittest

import numpy as np

from l2_dense_inventory import describe, partition


class InventoryTest(unittest.TestCase):
    def test_duplicate_slots_and_stable_first_use(self):
        fresh, slots, count, unique = partition('xyzytzwx', [1, 3], [2, 5], [2, 2])
        np.testing.assert_array_equal(fresh, [0, 4, 6])
        np.testing.assert_array_equal(slots, [3, 0, 2, 0, 4, 2, 5, 3])
        self.assertEqual((count, unique), (3, 2))

    def test_cross_cache_hit(self):
        fresh, slots, _, _ = partition('aa', [0], [1], [0])
        self.assertEqual(len(fresh), 0)
        np.testing.assert_array_equal(slots, [0, 0])

    def test_invalid_cache(self):
        for extra, mapping in [([1], [0]), ([1], []), ([0], [0]), ([-1], [1]), ([2], [1])]:
            with self.assertRaises(ValueError):
                partition('ab', [0], extra, mapping)

    def test_prefix_and_order(self):
        docs = [dict(docid=str(i), title='a', text=word) for i, word in enumerate(['bc', 'bd'])]
        keys, order, n = describe(docs, 3)
        self.assertEqual(keys[0], keys[1])
        self.assertEqual(n, 2)
        self.assertNotEqual(order, describe(reversed(docs), 3)[1])
        with self.assertRaises(ValueError):
            describe(docs * 2, 3)
