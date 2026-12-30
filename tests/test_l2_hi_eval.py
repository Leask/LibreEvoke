"""Reject contamination, grading drift, short-support drift and false promotion."""

import unittest

import numpy as np
from scipy import sparse

from l2_hi_eval import REFS, project, qualifies, score, stamp, targets
from l2_hi_supply import keys, overlap, parse
from l2_shape import partition


class TransferPilot(unittest.TestCase):
    def test_explicit_aliases(self):
        inp = parse(['q1\tTitle\n', 'q2\tAnother\n', 'q3\tLast\n'],
                    ['{"docid":"2#0","title":"c","text":"Body"}',
                     '{"docid":"2#1","title":"c","text":"Other"}'],
                    ['q1 0 2#0 1', 'q2 0 2#1 0'])
        a, b, c = keys(*inp)
        _, group = partition([a, b, c], k=2)
        self.assertEqual(group[0], group[1])
        self.assertNotEqual(group[1], group[2])
        prior = {('question', 'title'), ('body', 'body'), ('page', '2')}
        self.assertEqual(overlap(a, prior), dict(question=1, title=0, body=1))
        self.assertEqual(overlap(b, prior), dict(question=0, title=0, body=0))

    def test_zero_cases_and_ties(self):
        index = sparse.csc_matrix(np.ones((200, 1)))
        truth = targets('abc', ['p', 'n'], {'a': {'p': 1, 'n': 0}, 'b': {'n': 0}})
        value = score(sparse.csr_matrix(np.ones((3, 1))), index, truth)
        np.testing.assert_allclose(value[0], [(1. / np.log2(np.arange(10) + 2.)).sum() / 200., .5, .01, .5])
        np.testing.assert_allclose(value[1], [0., 0., .005, -1.])
        np.testing.assert_array_equal(value[2], [0., 0., 0., -1.])

    def test_short_rows(self):
        h = np.array([[1., 0.], [1., 0.], [0., 1.]])
        e = np.tile([1., 0.], (3, 1))
        result, movement = project(np.array([.5, 3., 1.]), h, e, np.eye(2) * .25, np.array([0, 1, 3]))
        np.testing.assert_allclose(result, [.5, 3.1875, .8125])
        np.testing.assert_allclose(movement, [0., .1875 / 4.])

    def test_clusters_and_gates(self):
        baseline = np.full((60, 4), .4)
        baseline[:5, 3] = -1.
        candidate = baseline.copy()
        candidate[::2, 0] += .012
        data = dict.fromkeys((*REFS, 'Lexical'), baseline)
        stats = stamp(np.repeat(np.arange(30), 2), dict(**data, Token=candidate))
        self.assertTrue(qualifies(stats)['advance'])
        np.testing.assert_allclose(stats['Hybrid']['ndcg']['ci'], [.006, .006])
        stats['Mean']['recall']['ci'][0] = -.00201
        self.assertFalse(qualifies(stats)['advance'])
        stats['Human']['ndcg']['ci'][0] = 0.
        self.assertFalse(qualifies(stats)['rank'])


if __name__ == '__main__':
    unittest.main()
