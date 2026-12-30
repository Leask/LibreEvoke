"""L2.50: match the teacher's head using one multiplier per index group."""

import numpy as np
from scipy.optimize import lsq_linear

from l1_encode import check

SIZE = 64
ARMS = ('Point', 'Gap', 'Sham')


def groups(head, added, df):
    check(head.has_canonical_format and head.shape == added.shape, 'Head')
    check(np.array_equal(head.indptr, added.indptr) and np.array_equal(head.indices, added.indices),
          'Posting keys')
    check((head.data > 0).all() and (added.data >= head.data).all(), 'Posting values')
    ratio = (added.data - head.data) / head.data
    freq = np.searchsorted([.001, .01, .1], df / head.shape[0], side='right')
    label = np.empty(head.nnz, dtype=np.int16)
    for a, b in zip(head.indptr[:-1], head.indptr[1:], strict=True):
        if a == b:
            continue
        rank = np.arange(b - a)
        bucket = np.empty_like(rank)
        bucket[np.argsort(-head.data[a:b], kind='stable')] = np.searchsorted([7, 31, 63], rank)
        quartile = np.empty_like(rank)
        quartile[np.argsort(ratio[a:b], kind='stable')] = (4 * rank) // (b - a)
        label[a:b] = 16 * bucket + 4 * freq[head.indices[a:b]] + quartile
    check(np.all((label >= 0) & (label < SIZE)), 'Group range')
    return label


def design(head, label, ids, query):
    part = head[ids]
    lengths = np.diff(part.indptr)
    row = np.repeat(np.arange(len(ids)), lengths)
    offset = head.indptr[ids] - part.indptr[:-1]
    group = label[np.arange(part.nnz) + offset[row]]
    value = part.data * query[part.indices]
    return np.bincount(row * SIZE + group, weights=value, minlength=len(ids) * SIZE).reshape(-1, SIZE)


def contributions(x, y, rng, verify=False):
    check(len(y) >= 2 and x.shape == (len(y), SIZE), 'Front')
    xc = x - x.mean(0)
    yc = y - y.mean()
    shuffled = rng.permutation(yc)
    point = x.T @ x / len(y)
    gap = xc.T @ xc / len(y)
    g = np.array([x.T @ y, xc.T @ yc, xc.T @ shuffled]) / len(y)
    if verify:
        i, j = np.triu_indices(len(y), 1)
        a = x[i] - x[j]
        for direct, derived in [(a.T @ a, gap), (a.T @ (y[i] - y[j]), g[1]),
                                (a.T @ (shuffled[i] - shuffled[j]), g[2])]:
            np.testing.assert_allclose(direct / len(y) ** 2, derived, atol=1.e-11, rtol=1.e-10)
    return point, gap, g


def fit(point, gap, g):
    check(g.shape == (len(ARMS), SIZE), 'Normal equations')
    ridge = .01 * np.maximum(np.diag(point), 1.e-12)
    out = {}
    for name, lhs, rhs in zip(ARMS, (point, gap, gap), g, strict=True):
        h = lhs + np.diag(ridge)
        root = np.linalg.cholesky(h).T
        y = np.linalg.solve(root.T, rhs)
        np.testing.assert_allclose(root.T @ root, h, atol=1.e-12, rtol=1.e-10)
        np.testing.assert_allclose(root.T @ y, rhs, atol=1.e-12, rtol=1.e-10)
        res = lsq_linear(root, y, bounds=(-.5, .5), method='bvls', tol=1.e-12)
        t = res.x
        check(res.success and np.max(np.abs(t)) <= .50000000001, 'Box solution')
        projected = (t - h @ t + rhs).clip(-.5, .5)
        check(np.max(np.abs(projected - t)) < 1.e-8, 'Stationarity')
        out[name] = t
    return out


def held_models(stats):
    result = {name: [] for name in ARMS}
    for held in range(len(stats)):
        train = [v for i, v in enumerate(stats) if i != held]
        n = sum(x[0] for x in train)
        check(n > 0 and stats[held][0] > 0, 'Fold count')
        params = fit(*(sum(x[j] for x in train) / n for j in (1, 2, 3)))
        for name, w in params.items():
            result[name].append(w)
    return {k: np.stack(v) for k, v in result.items()}


def compile_index(head, label, theta):
    result = head.copy()
    result.data = (head.data * (1. + theta[label])).astype(np.float16).astype(float)
    check(np.isfinite(result.data).all() and (result.data > 0).all(), 'Support')
    return result
