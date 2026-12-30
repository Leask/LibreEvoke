"""Synthetic controls only. No external data or trainer access."""

import unittest

import numpy as np
from scipy.sparse import csr_matrix

from l2_metrics import delta, describe, evaluate, summarize


class AuditTest(unittest.TestCase):
    def test_tie_at_ten(self):
        grades = np.array([0] * 10 + [3])
        scores = np.ones(11)
        got = evaluate(scores, grades, np.array([11]))
        expected = (1. / np.log2(np.arange(2, 12))).sum() / 11
        self.assertAlmostEqual(got[0, 0], expected)
        self.assertEqual(got[0, 1], .5)
        np.testing.assert_allclose(got, evaluate(scores, grades[::-1], np.array([11])))

    def test_empty_relevance_retained(self):
        n, p = evaluate(np.array([3., 2., 3., 2.]),
                        np.array([0, 0, 3, 0]), np.array([2, 2])).T
        np.testing.assert_equal(n, [0., 1.])
        self.assertTrue(np.isnan(p[0]))
        self.assertEqual(p[1], 1.)

    def test_postings_whole_panel(self):
        q = csr_matrix([[2., 0.], [1., 1.]])
        d = csr_matrix([[1., 0.], [0., 1.], [1., 2.]])
        s, c = describe(q, d, np.array([2, 1]))
        np.testing.assert_equal(s, [2., 0., 3.])
        self.assertEqual(c['visits'], 3.)
        self.assertEqual(c['doc_nnz'], 4)
        with self.assertRaises(ValueError):
            describe(q, d, np.array([2, 2]))

    def test_paired_bootstrap(self):
        self.assertEqual(delta(np.ones(9), np.zeros(9))['ci'], [1., 1.])
        with self.assertRaises(ValueError):
            evaluate(np.array([np.nan]), np.array([2]), np.array([1]))

    def test_no_pilot_promotion(self):
        y = np.tile([3, 0], 32)
        scores = {k: -y.astype(float) for k in
                  ('english', 'english_native', 'multi', 'multi_native', 'blank')}
        scores['teacher'] = y.astype(float)
        result = summarize(scores, y, np.full(32, 2))
        self.assertEqual(result['informative'], 32)
        self.assertFalse(result['teacher_candidate'])
        self.assertAlmostEqual(result['changes']['teacher-blank']['mean'],
                               1. - 1. / np.log2(3))

    def test_query_blind_teacher_rejected(self):
        y = np.tile([3, 0], 2048)
        scores = {k: -y.astype(float) for k in
                  ('english', 'english_native', 'multi', 'multi_native')}
        scores.update(teacher=y.astype(float), blank=y.astype(float))
        result = summarize(scores, y, np.full(2048, 2))
        self.assertFalse(result['teacher_candidate'])
        self.assertEqual(result['changes']['teacher-blank']['ci'], [0., 0.])


if __name__ == '__main__':
    unittest.main()
