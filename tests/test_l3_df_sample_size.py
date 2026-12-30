"""Enumerate all small control paths without using any retrieval scores."""

import itertools
import unittest

import numpy as np

from l3_df_sample_size import explain, marginal, standardize
from test_l3_df_sample import table


def paths(sizes, target):
    result = np.zeros(len(sizes))

    def sample(rest, step, p):
        if step == len(target):
            return
        n = target[step]
        legal = {i for i in rest if sizes[i] >= n}
        for i in legal:
            probability = p / len(legal)
            result[i] += probability * n / sizes[i]
            sample(rest - {i}, step + 1, probability)

    sample(set(range(len(sizes))), 0, 1.)
    return result


class Inclusion(unittest.TestCase):
    def test_every_small_assignment(self):
        for sizes in itertools.combinations_with_replacement(range(1, 5), 5):
            for picks in itertools.combinations_with_replacement(range(1, 5), 3):
                if any(a < b for a, b in zip(sizes[-3:], picks, strict=True)):
                    continue
                np.testing.assert_allclose(marginal(np.array(sizes), np.array(picks)),
                                           paths(sizes, picks[::-1]), rtol=1e-12)

    def test_impossible(self):
        with self.assertRaises(ValueError):
            marginal(np.array([1, 2, 7]), np.array([5, 5]))

    def test_equal_threads_and_different_sizes(self):
        np.testing.assert_allclose(marginal(np.full(4, 3), np.array([3, 1])), np.full(4, 1 / 3))
        np.testing.assert_allclose(marginal(np.array([1, 2, 3]), np.array([1])),
                                   [1 / 3, 1 / 6, 1 / 9])
        sizes = np.array([1, 1, 2, 2, 2, 2, 3, 3, 3])
        mix = standardize(sizes, np.array([0, 2, 3, 4]))
        np.testing.assert_array_equal(mix, [.5, .5, .75, .75, .75, .75, 0., 0., 0.])

    def test_not_quantile_expectation(self):
        docs = table([[1, 0], [0, 1]])
        q = table([[1, 0], [0, 1]])
        result = explain(q, docs, docs.matrix @ q.df, q.work(docs.df), np.full(2, .5), 1)
        self.assertEqual(result['p95_of_expectations_error'], 0.)
        # Either one-row sample has a maximum visit estimate of two, not one.
        self.assertEqual(max(q.work(docs.sampled(np.array([0]))) * 2), 2)
