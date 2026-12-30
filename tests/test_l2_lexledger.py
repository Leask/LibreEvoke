"""Regret identity and cost bins."""

import unittest

import numpy as np

from l2_lexledger import histogram, ledger


class LedgerTests(unittest.TestCase):
    def test_nonexclusive_losses(self):
        res = ledger(np.array([1., .5, .2, .2]), np.array([0., -.2, .1, .2]),
                     np.array([False, True, True, True]), np.array([0, 20, 10, 5]))
        self.assertAlmostEqual(res['parts']['abstained'], .25)
        self.assertAlmostEqual(res['parts']['wrong_choice'], .15)
        self.assertAlmostEqual(res['parts']['harm'], .05)
        self.assertAlmostEqual(res['regret'], .45)
        self.assertEqual(res['optimal'], 1)

    def test_boundaries(self):
        hist = histogram(np.array([1, 2, 20, 200]), np.array([.1, 0., -.2, .1]),
                         np.array([True, True, True, False]), 200)
        self.assertEqual(hist['rare']['gain'], 1)
        self.assertEqual(hist['medium']['visits'], 2)
        self.assertEqual(hist['common']['visits'], 20)
        self.assertEqual(hist['common']['harm'], 1)
