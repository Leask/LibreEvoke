"""Fit the effect of term co-activation using actual sparse rankings."""

import numpy as np

from l1_encode import check
from l1116_masssplit import evaluate

SEED = 119601
LIMIT = .25
SOURCES = ('colex', 'unpaired', 'frequency')
ARMS = (*SOURCES, 'opposite')
FIELDS = ('sign', 'minus', 'plus', 'motion', 'changed', 'train_w', 'train_p')


def binary(mat):
    z = mat.tocsr().astype(float, copy=True)
    z.sum_duplicates()
    z.eliminate_zeros()
    check((z.data > 0.).all(), 'Nonpositive source')
    z.data[:] = 1.
    return z


def activation(q, h, lq, ld, order):
    """Evaluate only the columns required by the lexical query batch."""
    check(np.array_equal(np.sort(order), np.arange(h.shape[0])), 'Not a permutation')
    check((np.diff(q.indptr) == 64).all(), 'Query width')
    check(h.shape[0] == ld.shape[0] > 0, 'Missing training products')
    df = np.asarray(h.sum(0)).ravel()
    prob = np.asarray(ld.sum(0)).ravel() / len(order)
    index = q.indices.reshape(-1, 64)
    out = np.empty_like(index, dtype=float)
    words = np.unique(lq.indices)
    b = ld[order][:, words].tocsc()
    left = lq[:, words].astype(float)
    norm = np.asarray(left.sum(1)).ravel()
    h = h.tocsc()
    for start in range(0, len(out), 128):
        sl = slice(start, start + 128)
        query = left[sl]
        used = np.unique(query.indices)
        ids, back = np.unique(index[sl].ravel(), return_inverse=True)
        hist = (h[:, ids].T @ b[:, used]).toarray()
        hist += prob[words[used]]
        hist /= 1. + df[ids, None]
        values = query[:, used] @ hist.T
        lookup = back.reshape(-1, 64)
        scale = np.where(norm[sl] > 0., norm[sl], 1.)
        out[sl] = np.take_along_axis(values, lookup, axis=1) / scale[:, None]
    check((out >= 0.).all() and (out <= 1. + 1.e-12).all(), 'Invalid probability')
    return out


def reorder(x, key, rng):
    rank = np.lexsort((rng.random(x.shape), key), axis=1)
    out = np.empty_like(x)
    np.put_along_axis(out, rank, np.sort(x, axis=1), axis=1)
    check(np.array_equal(np.sort(out, axis=1), np.sort(x, axis=1)), 'Distribution')
    return out


def design(q, d, left, right, ids, seed):
    rng = np.random.default_rng(seed)
    h, b = binary(d[ids]), binary(right[ids])
    x = activation(q, h, left, b, np.arange(len(ids)))
    null = activation(q, h, left, b, rng.permutation(len(ids)))
    df = np.asarray(h.sum(0)).ravel()[q.indices].reshape(-1, 64)
    return dict(colex=x, unpaired=reorder(x, null, rng), frequency=reorder(x, df, rng))


def encode(q, value, sign):
    v = q.data.astype(float).reshape(value.shape)
    center = (v * value).sum(1) / v.sum(1)
    x = v * (1. + sign * LIMIT * (value - center[:, None]))
    check(np.allclose(x.sum(1), v.sum(1), atol=1.e-12, rtol=1.e-12), 'Mass')
    result = q.copy()
    result.data[:] = x.ravel().astype('e')
    check(np.isfinite(result.data).all() and (result.data > 0.).all(), 'FP16 support')
    check(np.array_equal(q.indices, result.indices) and np.array_equal(q.indptr, result.indptr), 'Layout')
    return result


def value(table, key):
    parts = []
    for name, index in [('dual', 0), ('dual', 1), ('ordinary', 0), ('agree', 0)]:
        n = table[name]['n']
        count, _, link = table[name]['arms'][key][index]
        parts.extend((count / n, link))
    return float(np.mean(parts))


def select(db, paired, base, candidates, train):
    table = evaluate(db, paired, dict(base=base, **candidates), train)
    lo, hi = [value(table, k) for k in ('minus', 'plus')]
    chosen = 'plus' if hi > lo else 'minus'
    w = table['dual']['arms']
    dw, dp = [a[0] - b[0] for a, b in zip(w[chosen], w['base'])]
    return chosen, dict(sign=1 if chosen == 'plus' else -1, minus=lo, plus=hi,
                        train_w=dw, train_p=dp)


def screen(table):
    arms = table['dual']['arms']
    gate = {k: bool(np.all(np.array(arms['colex']) > np.array(v) + 1.e-12))
            for k, v in arms.items() if k != 'colex'}
    for task in ('ordinary', 'agree'):
        arms = table[task]['arms']
        gate[task] = all(bool((np.array(arms['colex'][0]) + 1.e-12 >= arms[k][0]).all())
                         for k in ('live', 'soft', 'lexical'))
    return gate
