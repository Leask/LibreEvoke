import unittest

import numpy as np
from scipy import sparse

from l2_fiqa import bm25, compact, split
from l2_fiqa_run import cos


class Fiqa(unittest.TestCase):
    def test_indirect_sharing(self):
        roots, held = split(['a b', 'B A', 'c', 'd', 'e'], [[0], [1], [1], [2], [3]],
                            ['credit', 'mortgage rate', 'RATE mortgage', 'auto'])
        self.assertEqual(roots.tolist(), [0, 0, 0, 0, 4])
        self.assertTrue((held[:4] == held[0]).all())

    def test_ambiguous_truth(self):
        with self.assertRaises(ValueError):
            split(['a'], [[0, 0]], ['credit'])

    def test_lexical_unique(self):
        q, d = bm25(['ab ab', 'AB', 'unseen'], ['ab', 'cd'])
        self.assertAlmostEqual(float((q @ d.T).toarray()[0, 0]), np.log(2.))
        self.assertEqual((q[0] != q[1]).nnz, 0)
        self.assertEqual(q[2].nnz, 0)

    def test_rounding_and_zero(self):
        x = sparse.csr_matrix([[1., 1.00001, 0.]])
        self.assertEqual(compact(x, 1).indices.tolist(), [0])
        self.assertAlmostEqual(cos(x, x), 1.)
        with self.assertRaises(ValueError):
            compact(x * 0, 1)
