"""Optional full-size synthetic check; no model, corpus or label files."""

from math import log2
import unittest

import numpy as np

from l2_answer_metrics import reference
from l2_reference_metrics import exhaustive
from l3_graded import evaluate
from l3_reference_crosscheck import four


def independent(values, ids, grades, positive_only):
    ordered = np.sort(values[values > 0] if positive_only else values)
    start = len(ordered) - np.searchsorted(ordered, values[ids], side='right')
    stop = len(ordered) - np.searchsorted(ordered, values[ids])
    ideal = sum(x / log2(2 + j) for j, x in enumerate(sorted(grades, reverse=True)[:10]))
    dcg = sum(g * sum(1. / log2(k + 2) for k in range(a, min(b, 10))) / max(1, b - a)
              for g, a, b in zip(grades, start, stop, strict=True))
    out = [dcg / ideal]
    for k in (50, 100, 1000):
        share = (np.minimum(stop, k) - np.minimum(start, k)) / np.maximum(1, stop - start)
        out.append(share[grades >= 2].mean())
    return out


class FullSize(unittest.TestCase):
    def test_eighteen_blockings(self):
        rng = np.random.default_rng(30112)
        n = 2303643
        positions = [0, 1, 8, 9, 10, 11, 39, 45, 48, 49, 52, 84, 97, 98, 99, 100,
                     156, 254, 970, 997, 998, 999, 1000, 1010, 2506, -1]
        binary = np.array([3, 1] * 13)
        graded = np.arange(len(positions)) % 4
        for s in (rng.normal(size=n), rng.integers(-16, 17, n).astype(float) / 16,
                  rng.choice([0., .25, 1., 2., 3.], n, p=[.9993, .00028, .00019, .00015, .00008])):
            ids = np.argsort(-s, kind='stable')[positions]
            for sparse in (True, False):
                v = s.clip(min=0.) if sparse else s
                gold = (ids, binary, np.zeros(len(ids), dtype=bool))
                ref = reference(v, *gold)[[0, 1, 2, 5]] if sparse else exhaustive(v, ids, binary)
                np.testing.assert_allclose(four(v, gold, sparse), ref, rtol=0., atol=1.e-12)
                target = independent(v, ids, graded, sparse)
                for width in (32768, 65536, n):
                    feed = ((j, v[j:j + width]) for j in range(0, n, width))
                    metrics = evaluate(feed, n, ids, graded, sparse=sparse)
                    actual = [metrics[k] for k in ('ndcg10', 'recall50', 'recall100', 'recall1000')]
                    np.testing.assert_allclose(actual, target, rtol=0., atol=1.e-12)
