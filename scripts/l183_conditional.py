"""Rectangles from exposure alone and a joint Bernoulli KL audit."""

import numpy as np
from scipy.special import expit

from l1_encode import check
from l123_bias import balance


def rectangles(keys, family, groups, keep, i, j):
    q, d = keys.T
    check((keep[i] & keep[j]).all() and (q[i] == q[j]).all(), 'Scope')
    a = np.where(d[i] < d[j], i, j)
    b = np.where(d[i] < d[j], j, i)
    check((family[d[a]] != family[d[b]]).all(), 'Family')
    check((groups[a] == groups[b]).all(), 'Crossed groups')
    order = np.lexsort((q[a], d[b], d[a], groups[a]))
    a, b = a[order], b[order]
    same = ((groups[a[1:]] == groups[a[:-1]]) & (d[a[1:]] == d[a[:-1]]) &
            (d[b[1:]] == d[b[:-1]]))
    check(not np.any(same & (q[a[1:]] == q[a[:-1]])), 'Repeated comparison')
    starts = np.r_[0, np.flatnonzero(~same) + 1]
    lengths = np.diff(np.r_[starts, len(a)])
    n = int(lengths @ (lengths - 1) // 2)
    check(0 < n < 5000000, 'Rectangle count')
    rows = []
    for size in np.unique(lengths[lengths > 1]):
        first = starts[lengths == size, None]
        u, v = np.triu_indices(size, 1)
        x, y = (first + u).ravel(), (first + v).ravel()
        rows.append(np.c_[a[x], b[x], a[y], b[y]])
    z = np.concatenate(rows)
    check(len(z) == n and np.all(q[z[:, 0]] < q[z[:, 2]]), 'Orientation')
    return z


def coverage(rect, dual, keys, group):
    rows = {tuple(x) for x in np.sort(rect, axis=1)}
    check(len(rows) == len(rect), 'Duplicate rectangle')
    hit = sum(int(tuple(x) in rows) for x in np.sort(dual, axis=1))
    q = keys[rect[:, ::2], 0]
    _, counts = np.unique(group[rect[:, 0]], return_counts=True)
    return dict(n=len(rect), queries=len(np.unique(q)), groups=len(counts),
                biggest=int(counts.max()), dyads=len(np.unique(q, axis=0)),
                strict=len(dual), covered=hit)


def divergence(a, b):
    return np.logaddexp(0., b) - np.logaddexp(0., a) + expit(a) * (a - b)


def decompose(t, s):
    x, y = t.T
    a, b = s.T
    event = np.logaddexp(0., x + y) - np.logaddexp(x, y)
    other = np.logaddexp(0., a + b) - np.logaddexp(a, b)
    prob = expit(event)
    same = divergence(x + y, a + b)
    opp = divergence(x - y, a - b)
    total = divergence(x, a) + divergence(y, b)
    parts = np.column_stack([divergence(event, other), (1. - prob) * opp, prob * same])
    check(np.allclose(total, parts.sum(1), atol=1.e-10, rtol=1.e-9), 'Chain rule')
    return np.column_stack((total, parts, opp, same))


def table(rows, group, scores, teacher, beta):
    def margins(v):
        return v[rows[:, ::2]] - v[rows[:, 1::2]]

    w = balance(group[rows[:, 0]])
    t = margins(teacher)
    out = {}
    for k, v in scores.items():
        diff = decompose(t, margins(v * beta))
        out[k] = dict(component=(w @ diff).tolist(), pooled=diff.mean(0).tolist())
    return out
