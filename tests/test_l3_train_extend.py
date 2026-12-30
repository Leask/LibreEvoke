"""The pilot is the immutable first block; the last one may be shorter."""

from unittest import TestCase
from unittest.mock import patch

import l3_train_extend as corpus


class Extension(TestCase):
    @patch.multiple(corpus, BLOCK=4, TOTAL=10)
    def test_tail(self):
        rows = list(corpus.blocks(enumerate(range(10))))
        self.assertEqual(rows, [(0, [0, 1, 2, 3]), (4, [4, 5, 6, 7]), (8, [8, 9])])

    @patch.multiple(corpus, BLOCK=4, TOTAL=8)
    def test_no_gap_or_stale_tail(self):
        self.assertEqual(len(list(corpus.blocks(enumerate(range(8))))), 2)
        for order in (range(7), range(9), (0, 1, 2, 3, 4, 4, 6, 7)):
            with self.assertRaises(ValueError):
                list(corpus.blocks(zip(order, order, strict=True)))
