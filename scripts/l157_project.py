"""Offline local projection of teacher score geometry; no retrieval API."""

from itertools import combinations_with_replacement

import numpy as np

from l1_encode import check

PAIRS = tuple(combinations_with_replacement(range(4), 2))


def assignment(family, seed):
    ids, inverse = np.unique(family, return_inverse=True)
    buckets = np.random.default_rng(seed).integers(4, size=len(ids))
    return buckets[inverse]


def pick(buckets, ix):
    x, y = buckets[ix[:, 0]], buckets[ix[:, 1]]
    lookup = np.full((4, 4), -1)
    for k, (i, j) in enumerate(PAIRS):
        lookup[i, j] = lookup[j, i] = k
    rows = lookup[x, y]
    check((rows >= 0).all() and (lookup[buckets[ix[:, ::2]], buckets[ix[:, 1::2]]]
                                 == rows[:, None]).all(), 'Inconsistent exclusion')
    return rows


def project(x, s, t, keep, rng):
    u = np.zeros((x.shape[1], 2))
    n = int(keep.sum())
    if n < 3:
        return u

    def centered(v):
        a = v[keep]
        return a - a.mean(0)

    z, base, goal = map(centered, (x, s, t))
    nb, ng = np.linalg.norm(base), np.linalg.norm(goal)
    ridge = .05 * np.square(z).sum() / (n - 1)
    if min(nb, ng, ridge) <= 1.e-14:
        return u
    residual = goal * (nb / ng) - base
    y = np.column_stack([residual, rng.permutation(residual)])
    gram = z @ z.T
    gram.flat[::n + 1] += ridge
    return z.T @ np.linalg.solve(gram, y)


def local(q, x, s, t, keep, rng):
    u = project(x, s, t, keep, rng)
    moved = (q[:, None] * np.clip(1. + u, .5, 2.)).astype('e').astype(float)
    check((moved > 0.).all() and np.isfinite(moved).all(), 'Quantization')
    update = x @ (moved / q[:, None] - 1.)
    return s + update[:, 0], s + update[:, 1], s + x @ u[:, 0]


def measure(q, x, base, teacher, bucket, seed):
    keep = np.isfinite(teacher)
    rng = np.random.default_rng(seed)
    out = dict(zip(('inside', 'inside_shuffle', 'inside_free'),
                   local(q, x, base, teacher, keep, rng), strict=True))
    for k in ('learned', 'shuffled', 'free'):
        out[k] = np.empty((len(base), len(PAIRS)))
    sizes = np.empty(len(PAIRS), int)
    for k, (a, b) in enumerate(PAIRS):
        take = keep & (bucket != a) & (bucket != b)
        sizes[k] = int(take.sum())
        vals = local(q, x, base, teacher, take, rng)
        for key, val in zip(('learned', 'shuffled', 'free'), vals, strict=True):
            out[key][:, k] = val
    return out, sizes


def differences(scores, ix, bucket):
    k = pick(bucket, ix)
    out = {}
    for name, s in scores.items():
        z = s[ix] if s.ndim == 1 else s[ix, k[:, None]]
        out[name] = z[:, ::2] - z[:, 1::2]
        check(np.isfinite(out[name]).all(), 'Unscored endpoint')
    return out
