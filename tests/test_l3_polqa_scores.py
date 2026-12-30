"""Readout controls: overlapping source slates, tied ranks and posting work."""

from itertools import permutations
import unittest

import numpy as np
from scipy.sparse import csr_matrix

from l3_polqa_scores import (
    allocate, bm25, comparisons, fixed_dot, interval, rank_replay, ranks, read,
)


class Scores(unittest.TestCase):
    def test_all_assignments_and_ties(self):
        slate = [(0, 'a', 'N', 1), (1, 'b', 'N', 0),
                 (2, 'c', 'Z', 1), (3, 'd', 'Z', 0)]
        for values in permutations([0., 1., 1., 2., 3.]):
            scores = np.array(values)
            row, = read(scores[None], [slate], [comparisons(slate)])
            n, z = (.5 + .5 * np.sign(scores[i] - scores[i + 1]) for i in (0, 2))
            np.testing.assert_allclose(row[:3], [(n + z) / 2, n, z])
            self.assertAlmostEqual(sum(row[-4:]), 1)
            self.assertEqual(row[4], ((values[0] > 0) + (values[2] > 0)) / 2)

    def test_same_page_and_repeated_generators(self):
        slate = [(0, 'x', 'Z', 0), (1, 'y', 'Z', 1), (2, 'y', 'Z', 0),
                 (3, 'z', 'NZ', 0), (4, 'z', 'N', 1)]
        self.assertEqual(comparisons(slate), {'Z': ((1,), (0,))})
        with self.assertRaises(ValueError):
            comparisons(slate[1:])

    def test_missing_slots_and_large_tie(self):
        x = np.ones(200)
        slate = [(5, 'a', 'N', 1), (100, 'b', 'N', 0)]
        a = ranks(x, slate)
        np.testing.assert_allclose(a, rank_replay(x, slate))
        self.assertAlmostEqual(a[1], .5)
        self.assertAlmostEqual(a[2], .005)
        self.assertAlmostEqual(a[4], .99)
        np.testing.assert_array_equal(ranks(x * 0, slate), [0, 0, 0, 0, 0, 1])

    def test_band_changes(self):
        q = csr_matrix([[1., 3., 6., 2.], [5., 1., 0., 0.], [0., 0., 1., 3.]])
        docs = np.zeros((10, 4))
        docs[:2, 0] = 1.
        docs[:, 1] = 1.
        docs[4, 2] = 2.
        d = csr_matrix(docs)
        arms, b = allocate(q, d)
        self.assertEqual(b['high_keys'], 2)
        self.assertEqual(b['high_only'], 1)
        self.assertEqual(b['high_work'], 24)
        for name, m in arms.items():
            scores, work = fixed_dot(m, d)
            np.testing.assert_allclose(scores, m.toarray() @ docs.T, rtol=1e-14)
            self.assertEqual(sum(work), 2 if name == 'masked' else 26)
            if name.startswith('within'):
                np.testing.assert_allclose(m[:, :2].sum(1), q[:, :2].sum(1))
        self.assertTrue((arms['within_high'][0, 2:].toarray() == [[6, 2]]).all())
        np.testing.assert_allclose(arms['lookup'][1].toarray(), [[1.5, 4.5, 0., 0.]])

    def test_singleton_fallback(self):
        q = csr_matrix([[1., 2., 0.], [0., 3., 1.]])
        arms, _ = allocate(q, csr_matrix(np.eye(3)))
        np.testing.assert_allclose(arms['lookup'][0].toarray(), [[1.2, 1.8, 0.]])

    def test_positive_idf(self):
        x = dict(query=['Kot Kot', 'COŚ'], document=['Kot', 'kot kot ale coś'])
        a, work = bm25(x)
        np.testing.assert_array_equal(work, [2, 1])
        idf = np.log(1.2)
        self.assertAlmostEqual(a[0, 0], idf * 2.2 / (1 + 1.2 * (.25 + .75 / 2.5)))
        self.assertAlmostEqual(a[0, 1], idf * 4.4 / (2 + 1.2 * (.25 + .75 * 4 / 2.5)))

    def test_condition_on_observed(self):
        x = np.array([.2, np.nan, -.1])
        samples = np.array([[0, 0, 1], [1, 2, 2], [0, 1, 2]])
        np.testing.assert_allclose(interval(x, samples), [.05, -.0925, .1925])
