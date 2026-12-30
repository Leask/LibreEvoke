"""Teacher batching, known-positive accounting and the primary decision."""

import unittest

import numpy as np

from l2_frontier_teacher import batches, metrics, summary


class TeacherTests(unittest.TestCase):
    def test_token_limit(self):
        n = np.repeat([1000, 32, 513], [40, 75, 41])
        parts = list(batches(n))
        for k in parts:
            self.assertLessEqual(len(k), 32)
            self.assertLessEqual(n[k].max() * len(k), 8192)
        np.testing.assert_array_equal(np.concatenate(parts), np.argsort(n, kind='stable'))

    def test_missing_and_blank(self):
        values = metrics(np.array([[0., -4.], [-2., -1.], [0., 4.]]), [2, 1],
                         np.array([True, False, False]), [1, 1])
        np.testing.assert_allclose(values, [[1., 1. / np.log2(3)], [0., 0.]])

    def test_blank_gate(self):
        ref = np.zeros((5, 2))
        result = np.ones((5, 2))
        self.assertFalse(summary(ref, result, np.arange(5))['summary']['passed'])
        result[:, 1] = 0.
        self.assertTrue(summary(ref, result, np.arange(5))['summary']['passed'])
