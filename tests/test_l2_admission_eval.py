"""Transfer tests independent of all experiment input files."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy import sparse

from l2_admission import MODES
from l2_admission_eval import compare, qualify, reference, roundtrip, score
from l2_marginal import metric


class ListEvalTest(unittest.TestCase):
    def test_ties(self):
        rng = np.random.default_rng(11)
        for n in (2, 5, 10, 11, 140, 201):
            for _ in range(6):
                scores = rng.integers(0, 5, n).astype(float)
                ids = rng.permutation(n)[:15]
                np.testing.assert_allclose(reference(scores, ids), metric(scores, ids)[0, :2])

    def test_disk(self):
        x = sparse.csc_matrix(([1., 2., .5], [65535, 1, 3], [0, 1, 3]), shape=(65536, 2))
        with tempfile.TemporaryDirectory() as dst:
            index, proof = roundtrip(x, Path(dst), 'sample')
        self.assertEqual(proof['size'], 24)
        rows, visits = score(sparse.csr_matrix([[1., 0.], [1., 1.], [0., 0.]]), index, [[65535], [1], [1]])
        np.testing.assert_array_equal(visits, [1, 3, 0])
        np.testing.assert_array_equal(rows, [[1., 1.], [1., 1.], [0., 0.]])
        with tempfile.TemporaryDirectory() as dst, self.assertRaises(AssertionError):
            roundtrip(sparse.csc_matrix([[.1]]), Path(dst), 'bad')

    def test_weighted_groups(self):
        a = np.zeros((3, 2))
        b = np.array([[1., 0.], [0., 1.], [0., 1.]])
        result = compare(dict(Rank=b, Full=a, Cut=a), [0, 1, 1])
        self.assertEqual(result['Full'], result['Cut'])
        self.assertAlmostEqual(result['Cut']['ndcg']['mean'], 1. / 3.)
        self.assertEqual(result['Cut']['ndcg']['ci'], [0., 1.])
        self.assertEqual(result['Cut']['recall']['wins'], 2)

    def test_require_all_controls(self):
        base = {k: dict(size=100, mean=1., p95=4.) for k in MODES}
        base['Full'] = dict(size=110, mean=2., p95=6.)
        ref = {k: dict(ndcg=dict(mean=.003, ci=[.001, .005]), recall=dict(ci=[-.002, .01]))
               for k in MODES if k != 'Rank'}
        self.assertTrue(qualify(ref, base)['advance'])
        ref['Grade']['ndcg']['ci'][0] = 0.
        self.assertFalse(qualify(ref, base)['advance'])
        ref['Grade']['ndcg']['ci'][0] = .001
        ref['Cut']['recall']['ci'][0] = -.0021
        self.assertFalse(qualify(ref, base)['advance'])
