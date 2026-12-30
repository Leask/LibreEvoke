"""Artificial omissions with known ground truth."""

from collections import Counter
import unittest

import numpy as np

from l2_conceal import K, merge, qualifies, quantify
from l2_impact_slates import slate


class ConcealTest(unittest.TestCase):
    def test_equivalent_to_remine_with_ties(self):
        rng = np.random.default_rng(26301)
        for _ in range(40):
            score = rng.integers(0, 10, 100).astype(float)
            pos = rng.choice(len(score), size=5, replace=False).tolist()
            ids, tau = slate(score, pos)
            for j in range(len(pos)):
                new, scale = slate(score, pos[:j] + pos[j+1:])
                np.testing.assert_array_equal(new, ids[merge(ids, score[ids], K + j)])
                self.assertEqual(tau, scale)

    def test_contested_and_absent(self):
        doc = np.arange(K + 2)
        score = np.r_[6., np.ones(K - 1), 5., 0.]
        lex = np.zeros_like(score)
        text = list(map(str, doc))
        c = Counter()
        trials = quantify(doc, score, lex, 1., text, c)
        self.assertEqual(c['omissions'], 2)
        self.assertEqual(c['entered'], 1)
        self.assertEqual(c['contested'], 1)
        self.assertEqual(c['below'], 1)
        self.assertEqual(trials[0]['docs'], [0, K])
        self.assertEqual(trials[0]['hidden'], K)
        text[K:] = [' A', 'a ']
        self.assertEqual(quantify(doc, score, lex, 1., text, c), [])
        self.assertEqual(c['alias_excluded'], 1)
        self.assertEqual(c['eligible'], 1)

    def test_single_choice(self):
        doc = np.arange(K + 2)
        score = np.r_[np.ones(K), 5., 2.]
        c = Counter()
        self.assertEqual(quantify(doc, score, score, 1., list(map(str, doc)), c), [])
        self.assertEqual(c['pushed'], 1)
        self.assertEqual(c['actual_down'], 0)

    def test_gate_counts_groups_not_trials(self):
        c = [Counter(groups=104, below=31), Counter(groups=24, below=1)]
        self.assertTrue(qualifies(c))
        c[1]['below'] = 0
        self.assertFalse(qualifies(c))
        self.assertFalse(qualifies([Counter(groups=400, below=280, contested=500)]))
