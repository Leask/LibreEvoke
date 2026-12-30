"""Ordered adjacent word postings on a fixed sparse slot budget."""

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit

from l1_encode import check
from l123_bias import balance
from l143_phrases import tokens


def phrases(text, limit):
    words = tokens(text)
    stream = ((a, b) for a, b in zip(words, words[1:]) if a != b)
    return list(dict.fromkeys(stream))[:limit]


def channel(texts, support, limit, vocab, reverse=False):
    idx, ptr = [], [0]
    for text, n in zip(texts, support, strict=True):
        for pair in phrases(text, min(limit, n // 4)):
            key = pair[::-1] if reverse else pair
            idx.append(vocab.setdefault(key, len(vocab)))
        ptr.append(len(idx))
    return np.array(idx, int), np.array(ptr, int)


def matrix(channel_data, width):
    idx, ptr = channel_data
    m = sparse.csr_matrix((np.ones(len(idx)), idx, ptr), shape=(len(ptr) - 1, width))
    m.sort_indices()
    check(m.has_canonical_format, 'Duplicate key')
    return m


def remove(x, reserved, frequency):
    check(x.has_canonical_format and len(reserved) == x.shape[0], 'Code shape')
    result = x.copy()
    for i, count in enumerate(reserved):
        if not count:
            continue
        a, b = x.indptr[i:i + 2]
        check(0 < count <= (b - a) // 4, 'Budget')
        col, v = x.indices[a:b], x.data[a:b]
        low = np.lexsort((col, v))[:(b - a) // 4]
        order = np.lexsort((col[low], v[low], -frequency[col[low]].astype(float)))
        result.data[a + low[order[:count]]] = 0.
    result.eliminate_zeros()
    check(np.array_equal(np.diff(x.indptr), np.diff(result.indptr) + reserved), 'Changed budget')
    return result


def cost(q, d):
    freq = np.bincount(d.indices, minlength=d.shape[1])
    return int(freq[q.indices].sum())


def train(base, hits, db, held, joint=False):
    rows, mass = [], []
    for name in (('ordinary', 'dual') if joint else ('ordinary',)):
        ix = db[name]
        ix = ix[~held[ix[:, 0]]]
        check(len(ix) and not held[ix].any(), 'Training split')
        a, b = ix[:, ::2].ravel(), ix[:, 1::2].ravel()
        rows.append(np.column_stack([base[a] - base[b], hits[a] - hits[b]]))
        mass.append(balance(db['group'][a]))
    x = np.vstack(rows)
    weight = np.concatenate(mass) / len(mass)
    scale = np.sqrt(weight @ np.square(x[:, 0]))
    check(scale > 0., 'Singular base')
    x[:, 0] /= scale

    def loss(theta):
        z = x @ theta
        v = weight @ np.logaddexp(0., -z) + .001 * theta[1] ** 2
        g = -(weight * expit(-z)) @ x + np.array([0., .002 * theta[1]])
        return v, g

    fit = minimize(loss, [1., 0.], jac=True, method='L-BFGS-B',
                   bounds=[(.02, 4.), (0., 4.)], options=dict(ftol=1.e-12, gtol=1.e-8))
    check(fit.success, str(fit.message))
    coef = float(np.float16(scale * fit.x[1] / fit.x[0]))
    check(np.isfinite(coef) and coef >= 0., 'Invalid shingle gain')
    return coef
