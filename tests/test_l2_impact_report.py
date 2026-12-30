"""Cross-check evaluation, macro averaging and promotion gates."""

import unittest

import numpy as np
from scipy import sparse

from l2_impact import ARMS
from l2_impact_evaluate import evaluate
from l2_impact_report import NAMES, compare, decide
from l2_impact_slates import setup
from l2_view_anchor import DOMAINS


class ImpactReportTest(unittest.TestCase):
    def test_stratified(self):
        sources = ['fever', 'fever', 'nq', 'hotpotqa']
        roles = dict(sources=sources, groups=list(range(4)))
        scores = {k: np.zeros((4, 2)) for k in NAMES}
        scores['Repair'][:2, 0] = 1.
        t, d, audit = compare(roles, scores, np.array([True, False, False, True]))
        self.assertAlmostEqual(t['macro']['Repair'][0], 1 / 3)
        self.assertAlmostEqual(d['Hybrid']['ndcg']['ci'][0], 1 / 3)
        self.assertEqual(audit['solved']['Repair']['improved'], 1)
        self.assertEqual(audit['conflict']['Repair']['gain'], 1.)
        c = dict(Repair=[100, 110], Hybrid=[100, 110])
        self.assertTrue(decide(t, d, c)['replicate'])
        d['Sham']['ndcg']['ci'][0] = 0.
        self.assertFalse(decide(t, d, c)['replicate'])

    def test_cpu_replay(self):
        n = 15
        roles = dict(ids=list(range(n)), groups=list(range(n)), sources=list(DOMAINS) * 5,
                     folds=list(range(5)) * 3, gold=[[i] for i in range(n)])
        rng = np.random.default_rng(4)
        q = sparse.csr_matrix(rng.random((n, 8)))
        d = sparse.csr_matrix(rng.random((120, 8)))
        slates = setup(roles, q, d, q, d)
        queries = dict.fromkeys(('Hybrid', *ARMS), q)
        result, solved, costs, mse = evaluate(roles, queries, d, q, d, slates)
        np.testing.assert_array_equal(result['Hybrid'], result['Sham'])
        self.assertEqual(mse['Hybrid'], mse['Repair'])
        self.assertEqual(costs['Hybrid'], costs['Compete'])
        self.assertEqual(len(solved), n)
        slates['frozen'][0, 0, 0] += .2
        with self.assertRaises(AssertionError):
            evaluate(roles, queries, d, q, d, slates)
