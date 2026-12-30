"""Marginalize a discrete single-action policy, never the scores."""

import numpy as np

from l1_encode import check

RULES = ('base', 'first', 'firstdrop', 'ties', 'drop', 'legal', 'same', 'cost')


def bracket(u, df, best):
    """Route mass to other entries with unchanged expected training DF."""
    dist = np.zeros(len(u))
    kept = 0
    for k in np.flatnonzero(best):
        valid = u == u[k]
        equal = valid & (df == df[k])
        equal[k] = False
        if equal.any():
            dist[equal] += 1. / equal.sum()
            continue
        lower = df[valid & (df < df[k])]
        higher = df[valid & (df > df[k])]
        if not len(lower) or not len(higher):
            kept += 1
            dist[k] += 1.
            continue
        a, b = lower.max(), higher.min()
        share = (df[k] - a) / (b - a)
        for level, p in [(a, 1. - share), (b, share)]:
            use = valid & (df == level)
            dist[use] += p / use.sum()
    return dist / best.sum(), 1. - kept / best.sum()


def policies(u, df, gain):
    check(len(u) == len(df) == len(gain), 'Action mismatch')
    if not (gain > 0).any():
        return None
    best = gain == gain.max()
    tied = best / best.sum()
    first = np.zeros(len(u))
    first[gain.argmax()] = 1.
    same = np.bincount(u, weights=tied)[u] / np.bincount(u)[u]
    cost, moved = bracket(u, df, best)
    check(np.allclose(np.bincount(u, weights=cost), np.bincount(u, weights=tied)), 'Removal')
    check(np.isclose(cost @ df, tied @ df, atol=1.e-8, rtol=1.e-12), 'DF')
    p = np.stack((first, tied, np.full(len(u), 1. / len(u)), same, cost))
    check(np.allclose(p.sum(1), 1.) and (p >= 0.).all(), 'Probabilities')
    return p, moved


def expectation(p, add):
    """Input columns are actions; output columns follow RULES."""
    n = len(add)
    base = np.zeros(n)
    a, b, c, d, e = (add @ p.T).T
    return np.column_stack((base, a, base, b, base, c, d, e))


def effects(p, remove, enter):
    out = expectation(p, enter)
    # A pure removal uses the same outgoing atom as its paired swap.
    drop = expectation(p, remove)
    drop[:, [2, 4]] = drop[:, [1, 3]]
    return out - drop


def probabilities(rows, sem, lexical, old, inc, u, v, policy):
    l, r = rows.T
    prior = (sem[l] + lexical[l]) - (sem[r] + lexical[r])
    result = np.empty((len(rows), len(RULES), 2))
    for j, sign in enumerate((1., -1.)):
        result[:, :, j] = (sign * prior[:, None]) > 0.
    if policy is None:
        return result
    p, _ = policy
    for start in range(0, len(rows), 256):
        sl = slice(start, start + 256)
        a, b = l[sl], r[sl]
        x, y = sem[a, None] - old[a][:, u], sem[b, None] - old[b][:, u]
        delta = (x + inc[a][:, v] + lexical[a, None]) - (y + inc[b][:, v] + lexical[b, None])
        drop = (x + lexical[a, None]) - (y + lexical[b, None])
        for j, sign in enumerate((1., -1.)):
            values = expectation(p, sign * delta > 0.)
            values[:, 0] = result[sl, 0, j]
            values[:, [2, 4]] = ((sign * drop > 0.) @ p[:2].T)
            result[sl, :, j] = values
    return result


def joint(sides, queries):
    check(sides.ndim == 4 and sides.shape[1] in (1, 2), 'Side shape')
    if sides.shape[1] == 2:
        check(np.all(queries[:, 0] != queries[:, 1]), 'Dependent choices')
    check(np.isfinite(sides).all() and np.all(sides >= 0.), 'Missing sides')
    check(np.all(sides.sum(-1) <= 1. + 1.e-8), 'Side probability')
    win, loss = np.moveaxis(sides.prod(1), -1, 0)
    return np.stack((win, win - loss), axis=-1)
