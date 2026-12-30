"""Transfer evaluation: pairing, scale replay and stopping decisions."""

import unittest

import numpy as np
from scipy import sparse

from l2_impact_slates import setup
from l2_residual_noise import ARMS
from l2_transfer_evaluate import evaluate
from l2_transfer_panel import DOMAINS
from l2_transfer_report import NAMES, compare, decide


class TransferReportTest(unittest.TestCase):
    def test_differences(self):
        roles = dict(sources=['nq', 'hotpotqa', 'nq'], groups=list(range(3)))
        scores = {k: np.zeros((3, 2)) for k in NAMES}
        scores['Robust'][1, 0] = 1.
        mask = np.array([True, False, True])
        table, delta, diag = compare(roles, scores, mask)
        self.assertEqual(table['macro']['Robust'][0], .5)
        self.assertEqual(diag['conflict']['Robust']['improved'], 1)
        cost = dict(Hybrid=[100, 110], Robust=[100, 110])
        self.assertTrue(decide(table, delta, cost)['replicate'])
        delta['Identity']['ndcg']['ci'][0] = 0.
        self.assertFalse(decide(table, delta, cost)['replicate'])

    def test_sparse(self):
        n = 10
        roles = dict(ids=list(range(n)), groups=list(range(n)), sources=list(DOMAINS) * 5,
                     folds=list(range(5)) * 2, gold=[[i] for i in range(n)])
        rng = np.random.default_rng(6)
        q = sparse.csr_matrix(rng.random((n, 8)))
        d = sparse.csr_matrix(rng.random((120, 8)))
        slates = setup(roles, q, d, q, d)
        queries = dict.fromkeys(('Hybrid', *ARMS), q)
        result, solved, costs, mse = evaluate(roles, queries, d, q, d, slates)
        self.assertEqual(set(result), set(NAMES))
        np.testing.assert_array_equal(result['Hybrid'], result['Robust'])
        self.assertEqual(mse['Hybrid'], mse['Identity'])
        self.assertEqual(costs['Hybrid'], costs['Plain'])
        self.assertEqual(len(solved), n)
