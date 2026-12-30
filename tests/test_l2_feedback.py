"""Synthetic checks for document-only compensation and frozen readout."""

import unittest

import numpy as np
from scipy import sparse

from l2_feedback import prefix, probes, project
from l2_feedback_run import decide, evaluate


class FeedbackTest(unittest.TestCase):
    def test_dense_solution(self):
        rng = np.random.default_rng(81)
        arr = rng.integers(0, 8, (57, 31)).astype(float)
        arr[arr < 4] = 0.
        arr[0] = 0.
        arr[1, :] = 5.
        doc = sparse.csr_matrix(arr)
        x = probes(doc, 7)
        gram = x.toarray().T @ x.toarray()
        arms, bounds, _ = project(doc, x, cap=10, block=5)
        dense = arms['Cut'].toarray()
        self.assertEqual(arms['Cut'][1].indices.tolist(), list(range(10)))
        for i, row in enumerate(dense.copy()):
            use = np.flatnonzero(row)
            r = gram[use] @ (arr[i] - row)
            b = gram[use][:, use].sum(1)
            inc = np.divide(r, b, out=np.zeros_like(r), where=b > 0.)
            dense[i, use] = (row[use] + inc).astype(np.float16)
        np.testing.assert_array_equal(arms['Add'].toarray(), dense)
        err = prefix(doc, x, arms, bounds, len(arr))
        self.assertLess(err['add'], err['cut'])
        other, _, _ = project(doc[:32], x, cap=10, block=11)
        for key in arms:
            self.assertEqual((other[key] != arms[key][:32]).nnz, 0)
            np.testing.assert_array_equal(arms['Cut'].indices, arms[key].indices)

    def test_unsupported_and_exact(self):
        d = sparse.csr_matrix([[1., 0., 2.], [0., 0., 0.]])
        x = sparse.csr_matrix([[1., 0., 0.]])
        arms, _, audit = project(d, x, cap=1)
        self.assertEqual(audit['missing'], 1)
        self.assertEqual((arms['Add'] != arms['Cut']).nnz, 0)
        arms, _, _ = project(d, probes(d), cap=3)
        self.assertEqual((arms['Add'] != d).nnz, 0)
        with self.assertRaisesRegex(ValueError, 'proxy'):
            project(d, -x, cap=1)
        with self.assertRaisesRegex(ValueError, 'FP16'):
            project(d * .1, x, cap=1)

    def test_fixed_gap_and_ranking(self):
        d = sparse.csr_matrix(np.arange(11., 0., -1.)[:, None])
        e = d.copy()
        e.data += 1.
        q = sparse.csr_matrix([[1.], [0.]])
        s, work, err = evaluate(q, dict(Original=d, Shift=e), [[0], [4]])
        np.testing.assert_array_equal(s['Shift'], [[1., 1.], [0., 0.]])
        self.assertEqual(work['Original'], work['Shift'])
        self.assertEqual(work['Original']['mean'], 5.5)
        np.testing.assert_allclose(err['Shift'], [np.sqrt(.5), 0.])

    def test_all_gates(self):
        delta = {k: {m: dict(mean=.002, ci=[.001, .003]) for m in ('ndcg', 'recall')}
                 for k in ('Cut', 'Shuffle', 'Original', 'WordOriginal')}
        cost = {p + k: dict(mean=n, p95=n, count=n)
                for p in ('', 'Word') for k, n in [('Original', 100), ('Add', 80)]}
        self.assertTrue(decide(delta, cost)['replicate'])
        cost['WordAdd']['p95'] = 81
        self.assertFalse(decide(delta, cost)['budget'])
        delta['Shuffle']['ndcg']['ci'][0] = 0.
        delta['WordOriginal']['recall']['ci'][0] = -.003
        decision = decide(delta, cost)
        self.assertFalse(decision['primary'] or decision['quality'])
