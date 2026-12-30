"""Synthetic end-to-end replay against independent sorted reference metrics."""

import json
import unittest

import numpy as np
from scipy import sparse

from l2_answer_metrics import reference
from l2_reference_metrics import exhaustive
from l3_attribution import report
from l3_frontier import Topic, audit


class Pipeline(unittest.TestCase):
    def test_full_collection(self):
        rng = np.random.default_rng(30007)
        m = 257
        slots = np.arange(m)
        slots[-1] = slots[0]
        repeated = np.bincount(slots, minlength=m) > 1
        data = rng.uniform(.0001, 1., (67, m))
        data[rng.random((67, m)) < .88] = 0.
        post = sparse.csr_matrix(data)
        rows = []
        for _ in range(32):
            w = rng.uniform(.01, 1., 67)
            token = w[:64].copy()
            shift = rng.uniform(-.24, .24, 64)
            token *= 1. + shift - np.average(shift, weights=token)
            ids = rng.choice(m, 7, replace=False)
            grade = np.array([3, 1, 3, 1, 1, 1, 1])
            teacher = rng.normal(size=m)[slots]
            topic = Topic(post, w, token, ids, grade)
            saved = {}
            for k, v in [('Token', np.r_[token, w[64:]]), ('Hybrid', w)]:
                vec = (sparse.csr_matrix(v[None, :]) @ post).toarray()[0]
                saved[k] = reference(vec, ids, grade, np.zeros(len(ids), bool))[[0, 1, 2, 5]]
            for k, v in [('WeMM', teacher), ('WeMM_BM25', teacher + topic.lex * .5)]:
                saved[k] = exhaustive(v, ids, grade)
            rows.append(audit(topic, teacher, .5, saved, slots, slots % 23 == 0, repeated))
        self.assertEqual(json.loads(json.dumps(rows, allow_nan=False, sort_keys=True)), rows)
        group = np.arange(32) % 11
        draws = np.random.default_rng(28201).integers(11, size=(4096, 11))
        stats = {name + str(k): report(rows, group, draws, k, name)
                 for k in (10, 100) for name in ('Token', 'Hybrid')}
        self.assertEqual(json.loads(json.dumps(stats, allow_nan=False, sort_keys=True)), stats)
        for k in ('Token10', 'Token100'):
            self.assertGreater(stats[k]['all_Simplex']['feasible_topics'], 0)
            self.assertGreaterEqual(stats[k]['all_Simplex']['feasible_topics'],
                                    stats[k]['all_Box']['feasible_topics'])
