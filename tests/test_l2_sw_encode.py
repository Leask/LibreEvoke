"""Validate role markers and tail truncation without model files."""

import unittest

import torch

from l2_sw_encode import marked


class Batch(dict):
    @property
    def input_ids(self):
        return self['input_ids']

    def to(self, device):
        return self


class MarkerTest(unittest.TestCase):
    def test_positions_and_masks(self):
        def fake_tok(texts, **options):
            self.assertEqual(options['max_length'], 511)
            self.assertTrue(options['truncation'])
            return Batch(input_ids=torch.tensor([[0, 3, 2], [0, 2, 9]]),
                         attention_mask=torch.tensor([[1, 1, 1], [1, 1, 0]]),
                         token_type_ids=torch.zeros(2, 3, dtype=torch.long))

        batch = marked(fake_tok, ['a', 'b'], 51)
        self.assertEqual(batch.input_ids.tolist(), [[0, 51, 3, 2], [0, 51, 2, 9]])
        self.assertEqual(batch['attention_mask'].tolist(), [[1, 1, 1, 1], [1, 1, 1, 0]])
        self.assertFalse(batch['token_type_ids'].any())
