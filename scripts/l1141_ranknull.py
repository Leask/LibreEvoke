"""Conditional sign evidence in fixed pairs of incumbent ranks."""

import numpy as np

from l1_encode import check
from l1137_contrast import DRAWS, PARTS

SEED = 114101


def order(score, edges, x):
    check(np.isfinite(score).all() and len(score) % 8 == 0, 'Score blocks')
    check(np.unique(edges).size == edges.size and len(edges) % 2 == 0, 'Disjoint pairs')
    ids = edges.reshape(-1, 4) // 8
    check((ids == ids[:, :1]).all() and len(np.unique(ids)) == len(ids), 'Clusters')
    ranks = np.argsort(np.argsort(-score.reshape(-1, 8), kind='stable'), axis=1).ravel()
    i, j = edges.T
    y = np.where(ranks[i] < ranks[j], 1., -1.)
    key = np.minimum(ranks[i], ranks[j]) * 8 + np.maximum(ranks[i], ranks[j])
    return key, y, (x[i] - x[j]) * y[:, None], int(np.sum(score[i] == score[j]))


def center(key, y):
    counts = np.bincount(key)
    total = np.bincount(key, y)
    return y - total[key] / counts[key]


def condition(key, y, x, ties, rng, draws=DRAWS):
    n = len(y)
    check(n > 2 and x.shape[0] == n and n % 2 == 0, 'Two comparisons')
    check((key[::2] != key[1::2]).all(), 'Same stratum twice')
    check((abs(y) == 1).all() and np.isfinite(x).all(), 'Bad data')
    centered = center(key, y)
    raw = y @ x / n
    delta = centered @ x / n
    influence = np.zeros_like(x)
    randomized = np.zeros((draws, x.shape[1]))
    mixed = active = 0
    for cell in np.unique(key):
        ids = np.flatnonzero(key == cell)
        if not np.any(centered[ids]):
            continue
        mixed += 1
        active += len(ids)
        z = x[ids] - x[ids].mean(0)
        m = len(ids)
        influence[ids] = centered[ids, None] * z * (m / (m - 1))
        table = np.broadcast_to(centered[ids], (draws, m))
        shuffled = rng.permuted(table, axis=1)
        check(np.max(abs(shuffled.sum(1))) < 1.e-9, 'Sign drift')
        randomized += shuffled @ z / n
    loo = (delta * n - influence[::2] - influence[1::2]) / (n - 2)
    for j in range(len(loo)):
        keep = np.arange(n) // 2 != j
        ref = center(key[keep], y[keep]) @ x[keep] / (n - 2)
        check(np.max(abs(ref - loo[j])) < 1.e-10, 'Cluster deletion')
    info = dict(cells=len(np.unique(key)), mixed=mixed, active=active,
                wrong=int(np.sum(y < 0)), error_queries=int(np.any(y.reshape(-1, 2) < 0, 1).sum()),
                ties=ties)
    return (raw, raw - delta, delta, x.mean(0), loo, randomized), info


def compare(left, right, cols):
    def view(b):
        raw, pred, delta, rank, loo, draws = (v[..., cols] for v in b)
        trace = (len(loo) - 1.) / len(loo) * np.square(loo - loo.mean(0)).sum()
        return raw, pred, delta, rank, loo, draws, float(delta @ delta - trace)

    a, p, u, h, drop, perm, one = view(left)
    b, q, v, k, other, null, two = view(right)
    reference = float(np.quantile((perm * null).sum(1), .95, method='higher'))
    cross = float(u @ v)
    worst = float(min(np.min(drop @ v), np.min(other @ u)))
    check(abs(a @ b - (p @ q + p @ v + u @ q + cross)) < 1.e-10, 'Dot accounting')
    return dict(raw=float(a @ b), ranks=float(h @ k), predictable=float(p @ q),
                left=float(u @ q), right=float(p @ v), cross=cross, worst=worst,
                a=one, b=two, null95=reference,
                passed=bool(min(one, two, worst) > 0 and cross > reference))


def compare_banks(banks, old):
    rng = np.random.default_rng(SEED)
    (a, x), (b, y) = [condition(*banks[k], rng) for k in 'ab']
    parts = {name: compare(a, b, cols) for name, cols in PARTS.items()}
    for name, record in parts.items():
        check(abs(record['raw'] - old[name]['cross']) < 1.e-10, 'Original direction')
    return dict(parts=parts, a=x, b=y)
