"""Synthetic full-width cross-check with a separate integer histogram."""

from math import log2
import unittest

import numpy as np
from scipy import sparse

from l3_query_actions import menu, replay


def oracle(hist, judged, grades):
    # Count all positive opponents including unjudged documents.
    tail = np.cumsum(hist[::-1], dtype=np.int64)[::-1]
    ideal = sum(g / log2(i + 2) for i, g in enumerate(sorted(grades, reverse=True)[:10]))
    gain = 0.
    hits = np.zeros(3)
    for score, g in zip(judged, grades, strict=True):
        if score:
            stop = tail[score]
            first = stop - hist[score]
            gain += g * sum(1 / log2(i + 2) for i in range(first, min(stop, 10))) / hist[score]
            if g >= 2:
                hits += np.clip(np.array([50, 100, 1000]) - first, 0, hist[score]) / hist[score]
    return [gain / ideal, *(hits / np.count_nonzero(grades >= 2))]


class FullMenu(unittest.TestCase):
    def test_all_actions(self):
        rng = np.random.default_rng(31015)
        n = 2303643
        rows, values = [], []
        for size in [4096] * 72 + [n // 5, n // 10]:
            rows.append(np.sort(rng.choice(n, size, replace=False)))
            values.append(rng.integers(1, 8, size))
        flat = np.concatenate(rows)
        bounds = np.cumsum([0] + [len(v) for v in rows])
        post = sparse.csr_matrix((np.concatenate(values).astype(float), flat, bounds), shape=(74, n))
        keys = rng.permutation(72)
        native = np.arange(72., 0., -1)
        opts = menu(keys, native, np.full(72, 4096))
        lex = {73: 32, 72: 64}
        base = np.zeros(n, dtype=np.int64)
        for key, weight in [*lex.items(), *zip(keys[:64], range(72, 8, -1), strict=True)]:
            base[rows[key]] += weight * values[key]
        hist = np.bincount(base, minlength=2048)
        ids = np.unique(np.r_[np.argsort(-base, kind='stable')[[0, 8, 9, 10, 49, 99, 100, 999, 1000]],
                              np.concatenate([rows[i][:2] for i in keys[56:]]), n - 1])
        grades = np.arange(len(ids)) % 4
        states = []
        results = replay(opts, lex, post, ids, grades)
        for (old, new), (observed, scores, kept) in zip(opts.moves, results, strict=True):
            self.assertLess(kept, n)
            # Original integer scores are updated only where the changed
            # keys occur. Correct the histogram without screening any ID.
            counts = hist.copy()
            original = base[ids].copy()
            if old:
                affected = np.unique(np.concatenate([rows[keys[i]] for i in old + new]))
                updated = base[affected].copy()
                for i, j in zip(old, new, strict=True):
                    for key, sign in ((keys[i], -1), (keys[j], 1)):
                        updated[affected.searchsorted(rows[key])] += sign * (72 - i) * values[key]
                counts -= np.bincount(base[affected], minlength=len(hist))
                counts += np.bincount(updated, minlength=len(hist))
                mask = np.isin(ids, affected)
                original[mask] = updated[affected.searchsorted(ids[mask])]
            np.testing.assert_array_equal(observed, original)
            expected = oracle(counts, original, grades)
            actual = [scores[name] for name in ('ndcg10', 'recall50', 'recall100', 'recall1000')]
            np.testing.assert_allclose(actual, expected, atol=1.e-12, rtol=0.)
            states.append(tuple(actual))
        self.assertEqual(len(states), 849)
        self.assertGreater(len(set(states)), 1)
        print('Integer replay', n, post.nnz, kept, len(ids), len(states), len(set(states)))
