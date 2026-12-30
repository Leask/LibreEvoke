"""End-to-end synthetic readout for the actual packed index candidates."""

import unittest

import numpy as np
from scipy import sparse

from l2_answer_evaluate import evaluate
from l2_answer_metrics import NAMES


class IndexTest(unittest.TestCase):
    def test_weighted_index(self):
        q = sparse.csr_matrix([[1., 1.]])
        d = sparse.csr_matrix(np.array([[1., .5], [.5, 1.], [1., 0.]], dtype='f4'))
        f = np.ones((4, 3))
        f[0, 1] = 1.07
        gold = [(np.array([0, 1]), np.array([1, 4]), np.array([False, True]))]
        for name in NAMES:
            table, cost, visits, count = evaluate(name, q, d, q, d, .1, f, gold)
            self.assertEqual(count, 0)
            self.assertEqual(cost['postings'], 5 if name in ('Lexical', 'Semantic') else 10)
            self.assertEqual(visits.tolist(), [cost['postings']])
            self.assertEqual(table[0, -1], 1. if name in ('Relative', 'ThinRelative') else .5)
