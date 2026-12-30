"""Predict rank changes under a constrained three-slot query intervention."""

from itertools import combinations

import numpy as np

from l1_encode import check

TRIPLES = np.array(list(combinations(range(16), 3)))
ARMS = ('learned', 'maximum', 'uniform', 'shuffled', 'smooth', 'reverse', 'oracle')


def weak(q):
    check(q.has_canonical_format and (np.diff(q.indptr) == 64).all(), 'Query budget')
    return np.argsort(q.data.reshape(-1, 64), axis=1, kind='stable')[:, :16]


def contribution(doc, rows, ids, weight):
    i = np.broadcast_to(rows[:, None], ids.shape)
    v = np.asarray(doc[i.ravel(), ids.ravel()]).reshape(ids.shape)
    return v.astype(float) * weight


def changes(db, qid, n, base, contribution, held):
    gain = np.zeros((n, 16))
    counts = {}
    for name in ('ordinary', 'dual'):
        ix = db[name]
        ix = ix[~held[ix[:, 0]]]
        check(len(ix) and not held[ix].any(), 'Split rows')
        a, b = ix[:, ::2].ravel(), ix[:, 1::2].ravel()
        check(np.array_equal(qid[a], qid[b]), 'Different queries')
        idx = qid[a]
        total = np.bincount(idx, minlength=n).clip(1)
        delta = np.zeros((n, 16))
        for start in range(0, len(a), 8192):
            sl = slice(start, start + 8192)
            left, right = a[sl], b[sl]
            old = base[left] > base[right]
            new = (base[left, None] - contribution[left]) > (base[right, None] - contribution[right])
            np.add.at(delta, idx[sl], new.astype(float) - old[:, None])
        counts[name] = int(np.count_nonzero(delta))
        gain += .5 * delta / total[:, None]
    return gain, counts


def center(x):
    return x - x.mean(1, keepdims=True)


def features(ids, weight, documents):
    col, value = documents.indices, documents.data.astype(float)
    width = documents.shape[1]
    count = np.bincount(col, minlength=width)[ids]
    mean = np.bincount(col, value, minlength=width)[ids] / count.clip(1)
    square = np.bincount(col, value * value, minlength=width)[ids] / count.clip(1)
    dev = np.sqrt(np.maximum(0., square - mean * mean))
    rank = np.broadcast_to(np.arange(16) / 15., ids.shape)
    raw = np.stack([np.log(weight), rank, np.log1p(count), mean, dev], axis=2)
    return count, raw


def learn(raw, ids, train, y):
    n = raw.shape[2]
    flat = raw[train].reshape(-1, n)
    z = (raw - flat.mean(0)) / flat.std(0).clip(1.e-8)
    x = center(np.concatenate([z] + [z[:, :, i:i + 1] * z[:, :, i:] for i in range(n)], axis=2))
    fit = x[train].reshape(-1, x.shape[2])
    goal = center(y[train]).ravel()
    normal = fit.T @ fit + .1 * len(fit) * np.eye(fit.shape[1])
    coef = np.linalg.solve(normal, fit.T @ goal)
    smooth = x @ coef
    index = ids[train].ravel()
    freq = np.bincount(index, minlength=ids.max() + 1)
    sums = np.bincount(index, goal - fit @ coef, minlength=len(freq))
    table = sums / (20. + freq)
    return smooth + table[ids], smooth, freq[ids]


def choose(cost, utilities, seed):
    saving = cost[:, TRIPLES].sum(2)
    maximum = saving.max(1, keepdims=True)
    ok = 10 * saving >= 9 * maximum
    draws = np.random.default_rng(seed).random(saving.shape)
    out = {}
    for k, pred in utilities.items():
        if k == 'uniform':
            u = draws
        else:
            u = pred[:, TRIPLES].sum(2)
        best = np.max(np.where(ok, u, -np.inf), axis=1, keepdims=True)
        candidates = ok & (u == best)
        win = np.argmax(np.where(candidates, saving, -1), axis=1)
        check(candidates[np.arange(len(cost)), win].all(), 'Budget selection')
        out[k] = TRIPLES[win]
    return out, ok.sum(1)


def prune(q, weak_ix, choice):
    out = q.copy()
    pos = np.take_along_axis(weak_ix, choice, axis=1)
    np.put_along_axis(out.data.reshape(-1, 64), pos, 0., axis=1)
    out.eliminate_zeros()
    check((np.diff(out.indptr) == 61).all(), 'Duplicate slot')
    return out
