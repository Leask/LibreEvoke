"""Check list work against exhaustive intersections and adversarial shifts."""

import unittest

import numpy as np
from scipy.sparse import csr_matrix

from l3_posting_work import decomposition, distribution, document_counts, support


class WorkTests(unittest.TestCase):
    def test_not_additive(self):
        q0 = csr_matrix([[1., 0., 0.]])
        q1 = csr_matrix([[0., 1., 0.]])
        stats, work, interaction = decomposition(q0, q1, np.array([2, 1, 1]), np.array([1, 3, 0]))
        self.assertEqual([x[0] for x in work.values()], [2, 1, 1, 3])
        self.assertEqual(stats['cross']['total'], 3)
        self.assertEqual(interaction.tolist(), [3])

    def test_stream_and_exhaustive(self):
        gen = np.random.default_rng(303)
        for _ in range(40):
            queries = [gen.integers(0, 8, (50, 13)) == 0 for _ in range(2)]
            docs = [gen.integers(0, 5, (29, 13)) == 0 for _ in range(2)]
            counts = [document_counts([csr_matrix(b.astype(float)) for b in np.array_split(d, 4)],
                                      13, 29) for d in docs]
            matrices = [csr_matrix(q.astype(float)) for q in queries]
            _, work, interaction = decomposition(*matrices, *counts)
            for name, i, j in [('frozen', 0, 0), ('query', 1, 0), ('document', 0, 1), ('joint', 1, 1)]:
                actual = [sum(np.count_nonzero(q & d) for d in docs[j]) for q in queries[i]]
                np.testing.assert_array_equal(work[name], actual)
            expected = (queries[1].astype(int) - queries[0]) @ (docs[1].astype(int) - docs[0]).sum(0)
            np.testing.assert_array_equal(interaction, expected)

    def test_amplitude_not_support(self):
        empty = csr_matrix((3, 2))
        a = csr_matrix([[0., 0.], [1., -2.], [0., 0.]])
        self.assertEqual(support(empty).tolist(), [0, 0])
        stats, work, _ = decomposition(a, a * .1, np.array([1, 3]), np.array([1, 3]))
        self.assertEqual(stats['frozen'], stats['joint'])
        self.assertEqual(work['joint'].tolist(), [0, 4, 0])

    def test_percentile_and_tail(self):
        self.assertEqual(distribution(np.arange(20))['p95'], 18)
        self.assertEqual(distribution(np.arange(21))['p95'], 19)
        first = np.zeros((100, 3))
        first[:, 0] = 1
        second = np.zeros_like(first)
        second[:94, 1] = 1
        second[94:, 2] = 1
        f = np.array([10, 1, 90])
        s, _, _ = decomposition(csr_matrix(first), csr_matrix(second), f, f)
        self.assertLess(s['joint']['mean'], s['frozen']['mean'])
        self.assertGreater(s['joint']['p95'], s['frozen']['p95'])

    def test_malformed(self):
        good = csr_matrix([[1., 1.]])
        self.assertTrue(good.has_canonical_format)
        for x in (0., np.nan, np.inf):
            with self.assertRaises(ValueError):
                support(csr_matrix(([x], [0], [0, 1]), shape=(1, 2)))
        with self.assertRaises(ValueError):
            document_counts([good], 2, 2)
        with self.assertRaises(ValueError):
            decomposition(good, good, np.array([1., 1.]), np.array([1, 1]))
        with self.assertRaises(ValueError):
            decomposition(good, good, np.array([2**63, 1], np.uint64), np.ones(2, int))
        good.indices[0] = 1
        with self.assertRaisesRegex(ValueError, 'Repeated'):
            support(good)
