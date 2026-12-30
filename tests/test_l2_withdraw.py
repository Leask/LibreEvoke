"""Reconstruction and lexical mass controls for the withdrawal test."""

import unittest

import numpy as np
from scipy import sparse

from l2_withdraw import match, split, visits


class TestWithdrawal(unittest.TestCase):
    def test_allocation(self):
        words = sparse.csr_matrix([[0., 0., 0.], [0., 3., 1.]])
        learned = sparse.csr_matrix([[0., 0., 0.], [0., 1.25, .75]])
        out, scale = match(words, learned)
        np.testing.assert_allclose(out.toarray(), words.toarray() * .5)
        np.testing.assert_allclose(scale, [.5])
        with self.assertRaises(ValueError):
            match(words, learned[:, ::-1])
        np.testing.assert_array_equal(visits(words, learned.tocsc()), [0., 2.])

    def test_orders(self):
        result = split(*np.array([[0., 1., 5., 10., 8.]]).T)
        self.assertEqual(result['semantic'][0], 3.)
        self.assertEqual(result['lexical'][0], 7.)
        self.assertEqual(result['allocation'][0], 2.)
        self.assertEqual(result['words'][0], 9.)
