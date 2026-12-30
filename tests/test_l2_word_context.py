"""Word order and token offsets; no network or model loads."""

import unittest

import numpy as np
from scipy import sparse

from l2_word_context import align, shifted, similarity


class ContextTests(unittest.TestCase):
    def test_prefix_does_not_count_as_query_evidence(self):
        spans = shifted([(0, 0), (0, 5), (5, 6), (6, 12), (13, 16)], 'query: ')
        self.assertEqual(align('query tax', spans, {'query': 0, 'tax': 1}), ([0, 1], [[3], [4]]))

    def test_expansion_and_repeats(self):
        vocab = {'strasse': 2, 'tax': 1}
        keys, spans = align('Straße tax TAX?', [(0, 0), (0, 4), (4, 6), (7, 10),
                                                  (11, 14), (14, 15), (0, 0)], vocab)
        self.assertEqual(keys, [1, 2])
        self.assertEqual(spans, [[3, 4], [1, 2]])

    def test_unknown_and_uncovered(self):
        self.assertEqual(align('new old', [(0, 3)], {'old': 5}), ([5], [[]]))

    def test_sparse_cosine(self):
        a = sparse.csr_matrix([[1., 0.], [0., 2.]])
        b = sparse.csr_matrix([[1., 0.], [1., 0.]])
        np.testing.assert_array_equal(similarity(a, b), [1., 0.])
