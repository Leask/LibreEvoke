"""Cost pricing tests. No research data required."""

import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

from l3_df_sample import Benchmark, Groups, Support, p95, qualifies, reference
from l3_df_sample_run import blocks


def table(rows):
    return Support(sparse.csr_matrix(rows), len(rows[0]))


class Price(unittest.TestCase):
    def test_signed_counts_ties_and_macro(self):
        docs = table([[1, 1, 1, 0], [1, 1, 0, 0], [1, 0, 1, 0], [1, 0, 0, 0]])
        q = table([[1, 2, 8, 0], [1, 0, 0, 9], [0, 2, 2, 0]])
        base = Benchmark(q, docs)
        result = base.report(np.array([1, 1, 2, 0]), 2)
        self.assertEqual(result['pairs'], 3)
        self.assertEqual(result['true_ties'], 2)
        self.assertEqual(result['informative'], 2)
        self.assertEqual(result['wrong'], 1)
        self.assertEqual(result['ties'], 1)
        self.assertEqual(result['unweighted'], .5)
        self.assertEqual(result['macro'], .375)
        self.assertEqual(result['pooled'], .375)
        self.assertEqual(result['p95_error'], 0.)
        self.assertAlmostEqual(result['query_mae'], 1 / 3)
        self.assertEqual(result['mean_error'], 0.)

    def test_oracle_and_exact_complement(self):
        docs = table([[1, 1, 1, 1], [1, 1, 1, 0], [1, 1, 0, 0], [1, 0, 0, 0]])
        q = table([[1, 1, 1, 0], [1, 0, 0, 1], [1, 1, 0, 0]])
        base = Benchmark(q, docs)
        self.assertEqual(base.report(docs.df, docs.rows)['pooled'], 0)
        self.assertEqual(base.report(4 - docs.df, docs.rows)['pooled'], 1)
        self.assertEqual(base.report(np.ones(4, dtype=int), 1)['pooled'], .5)
        actual = base.report(np.array([2, 3, 1, 1]), 3)
        self.assertAlmostEqual(actual['pooled'], 2 / 8)
        self.assertAlmostEqual(actual['macro'], (1 / 4 + 0 + 1) / 3)

    def test_replay_independent_of_weight(self):
        rng = np.random.default_rng(918)
        for _ in range(20):
            positive = rng.integers(0, 2, size=(40, 12))
            positive[:, 0] = 1
            docs = table(positive)
            ids = rng.choice(40, 9, replace=False)
            q = table(positive[:7] * rng.uniform(.1, 8., size=(7, 12)))
            counts = docs.sampled(ids)
            exact = positive.sum(axis=0)
            np.testing.assert_array_equal(counts, positive[ids].sum(axis=0))
            base = Benchmark(q, docs)
            want = [reference(np.flatnonzero(row), exact, counts) for row in positive[:7]]
            actual = base.report(counts, len(ids), (want, positive[:7] @ counts))
            self.assertEqual(actual['mass'], sum(entry[3] for entry in want))

    def test_bad_inputs(self):
        docs = table([[1, 0], [1, 1]])
        for ids in ([0, 0], [], [-1], [2], [.1]):
            with self.assertRaises(ValueError):
                docs.sampled(ids)
        with self.assertRaises(ValueError):
            table([[1, 1], [0, 0]])
        with self.assertRaises(ValueError):
            table([[1, -1]])
        dup = sparse.csr_matrix(([1, 2], [0, 0], [0, 2]), shape=(1, 2))
        with self.assertRaises(ValueError):
            Support(dup, 2)
        with self.assertRaises(ValueError):
            Benchmark(table([[1, 1]]), table([[1, 1]]))

    def test_group_constraints(self):
        labels = np.repeat(np.arange(6), [1, 2, 2, 3, 4, 4])
        selected = np.array([0, 2, 8, 10, 11, 12, 13])
        groups = Groups(labels, selected)
        for seed in range(50):
            block = groups.threads(np.random.default_rng(seed))
            self.assertEqual(len(np.unique(block)), len(selected))
            self.assertEqual(sorted(np.unique(labels[block], return_counts=True)[1]), [1, 1, 2, 3])
            np.testing.assert_array_equal(groups.threads(np.random.default_rng(seed)), block)
            matched = groups.matched(np.random.default_rng(seed))
            self.assertEqual(len(np.unique(matched)), len(selected))
            np.testing.assert_array_equal(np.sort(labels[matched]), np.sort(labels[selected]))

    def test_size_and_decision(self):
        self.assertEqual(p95(np.arange(20)), 18)
        self.assertEqual(p95(np.arange(256)), 243)
        item = dict(pooled=.01, mean_error=-.02, p95_error=.02)
        self.assertTrue(qualifies(item))
        for key, value in [('pooled', .01001), ('mean_error', -.0201), ('p95_error', -.0201)]:
            self.assertFalse(qualifies({**item, key: value}))

    def test_only_unmixed_queries(self):
        files = {f'query-{i:06d}.npz': 'unused' for i in (0, 32)}
        names = []

        def shard(_, name, __):
            names.append(name)
            return name

        class Block(dict):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def load(name, allow_pickle):
            self.assertFalse(allow_pickle)
            start = int(name[6:12])
            n = 32 if not start else 224
            return Block(start=start, shape=[n, 32768], data=np.ones(n, dtype='f2'),
                         indices=np.arange(n), indptr=np.arange(n + 1))

        with patch('l3_df_sample_run.file', shard), patch('l3_df_sample_run.np.load', load):
            q = blocks(None, files, 'query')
            self.assertEqual(q.rows, 256)
            self.assertEqual(names, list(files))
            with self.assertRaises(ValueError):
                blocks(None, files, 'readout')
