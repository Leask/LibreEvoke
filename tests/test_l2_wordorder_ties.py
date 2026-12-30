import unittest
from fractions import Fraction

from l2_wordorder_ties import compare, curve


class DiscountCounts(unittest.TestCase):
    def test_tie_crosses_cut(self):
        self.assertEqual(curve([3] + [0] * 10, [0] * 11), (Fraction(100, 11),) * 10)

    def test_equal_gain_different_ties(self):
        self.assertEqual(compare([3, 3, 0], [1, 1, 0], [3, 2, 1]), ('same', 0.))
        self.assertEqual(compare([0, 0], [1, 2], [2, 2]), ('same', 0.))

    def test_directions(self):
        w, x = compare([3, 1], [2, 0], [1, 2])
        l, y = compare([3, 1], [1, 2], [2, 0])
        self.assertEqual((w, l), ('win', 'loss'))
        self.assertEqual(x, -y)
