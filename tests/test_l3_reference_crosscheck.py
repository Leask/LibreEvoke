"""Independent crosscheck vs full sort and batched sparse multiplication."""

import unittest

import numpy as np
from scipy import sparse

from l2_answer_metrics import reference
from l2_reference_metrics import exhaustive
from l3_reference_crosscheck import ARMS, DENSE, four, replay


def fixture():
    rng = np.random.default_rng(880403)
    n, m = 8, 1049
    # Include unused query dimensions, many zero hits, quantized ties,
    # duplicate dense inputs, and noncontiguous key IDs.
    x = rng.integers(1, 5, (n, 6)).astype(float) / 4
    x[:, 1::3] = 0.
    t = x.copy()
    t[:, [0, 2]] = x[:, [2, 0]]
    shift = np.tile([.125, -.125], (n, 1))
    b = x.copy()
    b[:, [0, 2]] *= 1. + shift
    lex = x.copy()
    lex[:, :3] = 0.
    matrices = dict(Hybrid=x, Token=t, Band=b, Lexical=lex, Semantic=x - lex)
    post = rng.integers(0, 8, (6, m)).astype(float) / 8
    post[rng.random((6, m)) < .94] = 0.
    post = sparse.csr_matrix(post)
    truth = [(rng.choice(m, 9, replace=False), np.array([3, 3, 3, 1, 1, 1, 1, 1, 1]),
              np.zeros(9, dtype=bool)) for _ in range(n)]
    cosines = rng.integers(-4, 4, (n, m - 15)).astype(float) / 4
    slots = np.arange(m) % cosines.shape[1]
    scores = {k: (sparse.csr_matrix(v) @ post).toarray() for k, v in matrices.items()}
    scores['WeMM'] = cosines[:, slots]

    def energy(matrix):
        centered = matrix - matrix.mean(axis=1, keepdims=True)
        return np.linalg.norm(centered)

    scale = energy(scores['WeMM']) / energy(scores['Lexical'])
    scores['WeMM_BM25'] = scores['WeMM'] + scale * scores['Lexical']
    tables = {}
    for k, matrix in scores.items():
        rows = []
        for row, gold in zip(matrix, truth, strict=True):
            v = exhaustive(row, gold[0], gold[1]) if k in DENSE else reference(row, *gold)[[0, 1, 2, 5]]
            rows.append(v)
        tables[k] = np.array(rows)
    return dict(q=sparse.csr_matrix(x), token=sparse.csr_matrix(t), post=post, truth=truth,
                cosines=cosines, slots=slots, tables=tables, scale=scale, shifts=shift, width=2)


class Recheck(unittest.TestCase):
    def test_all_arms(self):
        fields = fixture()
        result = replay(**fields)
        self.assertEqual(result['checked'], 224)
        self.assertEqual(set(result['max_abs_error']), set(ARMS))
        self.assertLess(max(max(x) for x in result['max_abs_error'].values()), 1.e-12)

    def test_coverage_is_not_optional(self):
        for k in ('WeMM', 'WeMM_BM25', 'Band', 'Token'):
            fields = fixture()
            col = fields['tables'][k]
            col[-1, 2] = .125 if col[-1, 2] == 0 else 0.
            self.assertRaisesRegex(ValueError, 'Score mismatch: ' + k, replay, **fields)

    def test_global_scale(self):
        fields = fixture()
        fields['scale'] *= 1.1
        with self.assertRaises((ValueError, AssertionError)):
            replay(**fields)

    def test_signed_and_positive_only_treat_zero_differently(self):
        truth = (np.array([1, 2]), np.array([1, 3]), np.zeros(2, dtype=bool))
        sparse_values = four(np.zeros(256), truth, True)
        dense_values = four(np.zeros(256), truth, False)
        np.testing.assert_array_equal(sparse_values, [0., 0., 0., .5])
        self.assertEqual(dense_values[1], 100. / 256)
        self.assertEqual(dense_values[2], 2. / 256)
        self.assertEqual(dense_values[3], .5)

    def test_bad_binary_identity_or_scale(self):
        fields = fixture()
        fields['truth'][0][1][0] = 2
        self.assertRaisesRegex(ValueError, 'Binary FIT', replay, **fields)
        fields = fixture()
        fields['token'].data[2] *= 2
        self.assertRaises(AssertionError, replay, **fields)
