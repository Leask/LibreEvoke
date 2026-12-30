import unittest

from l2_side import effects


class Side(unittest.TestCase):
    def test_interaction_is_not_double_counted(self):
        x = effects(10., 9., 7., 4.)
        self.assertEqual(x['query'], -2.)
        self.assertEqual(x['document'], -4.)
        self.assertEqual(x['interaction'], -2.)
        self.assertEqual(x['query'] + x['document'], x['joint'])
