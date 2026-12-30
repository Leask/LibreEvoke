"""Synthetic tests of the partner readout and source weighting."""

import unittest

import numpy as np
from scipy import sparse

from l2_partner_audit import compare_values, encode, sample
from l2_partner_metrics import compare, decide


class ReadoutTest(unittest.TestCase):
    def test_equal_source_pair(self):
        roles = dict(groups=[0, 0, 1, 1, 2, 2, 3, 4, 5], paired=6,
                     sources=['fever'] * 4 + ['nq', 'nq', 'fever', 'nq', 'hotpotqa'])
        rows = {k: np.zeros((9, 2)) for k in ['Independent', 'Sham', 'Paired', 'Hybrid', 'Semantic']}
        rows['Paired'][4:6, 0] = [.8, .2]
        rows['Paired'][6:, 0] = .6
        macro, delta = compare(roles, rows)
        self.assertAlmostEqual(macro['pairs']['Paired'][0], .25)
        self.assertAlmostEqual(macro['weaker']['Paired'][0], .1)
        self.assertAlmostEqual(macro['ordinary']['Paired'][0], .6)
        self.assertEqual(delta['pairs']['Independent']['ndcg']['ci'], [.25, .25])
        cost = dict(Hybrid=[1, 1], Paired=[1, 1])
        self.assertTrue(decide(delta, cost)['replicate'])
        delta['pairs']['Independent']['fever']['mean'] = -.001
        self.assertFalse(decide(delta, cost)['replicate'])
        roles['groups'][-1] = 0
        with self.assertRaisesRegex(ValueError, 'Pair identities'):
            compare(roles, rows)

    def test_key_mapping(self):
        q = sparse.csr_matrix([[0., .5, .2], [1., 0., 0.]])
        result = encode(q, np.array([[0., .9, 0.], [.7, 0., 0.]]))
        np.testing.assert_array_equal(result.toarray(), [[0., 0., .9], [.7, 0., 0.]])
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            compare_values(np.array([np.nan]), np.zeros(1))

    def test_noncontiguous_audit(self):
        h = np.array([2, 3, 6, 7, 8, 9, 11])
        sample_ids = sample(h, 10, np.array(['fever'] * 8 + ['nq'] * 4), np.array([1, 2, 3, 7, 0, 0, 8]))
        np.testing.assert_array_equal(sample_ids, h[:-1])
