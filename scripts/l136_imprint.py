"""One-step bank supervision of existing positive FP16 document codes."""

import numpy as np
from scipy.stats import rankdata

from l1_encode import check

SEED = 13601
ARMS = ('learned', 'shuffled', 'self', 'opposite', 'random')


def unit(v):
    z = v - v.mean(0)
    n = np.linalg.norm(z, axis=0)
    return z / np.maximum(n, 1.e-12), n


def utility(response, teaching):
    s, _ = unit(response)
    return (s * teaching).sum(0)


def derivative(response, teaching):
    """Gradient along probe scores for each document separately."""
    s, n = unit(response)
    return (teaching - s * (s * teaching).sum(0)) / np.maximum(n, 1.e-12)


def budget(w):
    check(w.ndim == 2 and np.array_equal(w, w.astype('e')), 'FP16 input')
    check((w >= 0.).all() and (w.max(1) > 0.).all() and (w < 32768.).all(), 'Invalid weight')
    grid = np.exp2(np.maximum(-24., np.floor(np.log2(w.max(1) * 1.25)) - 10.))
    nxt = np.exp2(np.floor(np.log2(np.maximum(w, 2. ** -14))) + 1.)
    cap = np.floor(np.minimum(.25 * w, nxt - w) / grid[:, None]).astype(int)
    bound = np.floor(w.sum(1) / (32. * grid)).astype(int)
    # Leave a largest-slot gap so no component can be used in both tails.
    amount = np.minimum(bound, (cap.sum(1) - cap.max(1)) // 2)
    return grid, cap, amount


def move(w, priority, ties, limit):
    grid, cap, amount = limit
    check(np.isfinite(priority).all(), 'Nonfinite priority')
    order = np.lexsort((ties, priority), axis=1)
    c = np.take_along_axis(cap, order, axis=1)

    def take(u):
        return np.clip(amount[:, None] - u.cumsum(1) + u, 0, u)

    delta = np.zeros_like(w)
    tails = take(c[:, ::-1])[:, ::-1] - take(c)
    np.put_along_axis(delta, order, tails * grid[:, None], axis=1)
    check(np.array_equal(abs(delta).sum(1), 2 * amount * grid), 'Amount drift')
    check((delta.sum(1) == 0.).all() and (abs(delta) <= .25 * w).all(), 'Mass drift')
    check(np.array_equal(w + delta, (w + delta).astype('e')), 'Rounding drift')
    return delta


def dense_row(d):
    n = np.diff(d.indptr)
    row = np.repeat(np.arange(len(n)), n)
    col = np.arange(d.nnz) - d.indptr[row]
    w = np.zeros((len(n), n.max()))
    w[row, col] = d.data
    return w, row, col


def imprint(q, d, source, teacher, fit, perm, rng):
    check(source.shape == teacher.shape == (q.shape[0], d.shape[0]), 'Wrong axes')
    check(fit.any() and (~fit).any() and np.array_equal(np.sort(perm), np.arange(fit.sum())),
          'Invalid probe split')
    w, row, col = dense_row(d)
    limit = budget(w)
    ties = rng.random(w.shape)
    s = source[fit]
    t, _ = unit(rankdata(teacher[fit], axis=0))
    own, _ = unit(rankdata(s, axis=0))
    valid, _ = unit(rankdata(teacher[~fit], axis=0))
    bank = q[fit].T

    def gradient(target):
        y = bank @ derivative(s, target)
        g = np.zeros_like(w)
        g[row, col] = y[d.indices, row]
        return g

    g = gradient(t)
    priorities = dict(learned=g, shuffled=gradient(t[perm]), self=gradient(own),
                      opposite=-g, random=rng.normal(size=w.shape))
    result = {}
    metrics = {}
    for k in ('frozen', *ARMS):
        response = source
        if k != 'frozen':
            update = move(w, priorities[k], ties, limit)
            step = d.copy()
            step.data = update[row, col]
            response = source + (q @ step.T).toarray()
            result[k] = step.data
        metrics[k] = np.array([utility(response[fit], t).sum(),
                               utility(response[~fit], valid).sum()])
    return result, metrics, int(np.count_nonzero(limit[2]))
