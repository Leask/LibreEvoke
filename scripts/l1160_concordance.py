"""Cross-link predictive concordance of signed atom targets."""

import numpy as np
from scipy import sparse

from l1_encode import check
from l11_metrics import cut

SEED = 116001
DRAWS = 63
ARMS = ('identity', 'context', 'difference')


def targets(utility, force):
    u = np.stack((utility.mean(2), utility.mean(1)), axis=1)
    v = np.stack((-force[:, :8], force[:, 8:]), axis=1)
    result = {}
    for name, t in [('utility', u), ('force', v)]:
        centered = t - t.mean(2, keepdims=True)
        r = np.linalg.norm(centered, axis=2, keepdims=True)
        result[name] = np.divide(centered, r, out=np.zeros_like(t), where=r > 1.e-15)
    return result


def permutations(a, seed):
    def bins(x):
        return np.searchsorted(np.quantile(x, [.2, .4, .6, .8]), x)

    check((a[:, -1] > 0.).all(), 'Band')
    block = 5 * bins(a[:, 7]) + bins((a[:, 0] - a[:, -1]) / a[:, 7])
    order = np.tile(np.arange(len(a)), (DRAWS + 1, 1))
    rng = np.random.default_rng(seed)
    for k in np.unique(block):
        rows = np.flatnonzero(block == k)
        for dst in order[1:]:
            dst[rows] = rng.permutation(rows)
    check((block[order] == block).all(), 'Null strata')
    return order


def similarity(q):
    context = cut(q, 56)
    freq = np.bincount(context.indices, minlength=context.shape[1])
    context.data = (20 * freq[context.indices] <= q.shape[0]).astype(np.float32)
    context.eliminate_zeros()
    return (context @ context.T).toarray()


def neighbors(cols, links, overlap):
    """Only same-atom, cross-link pairs within one role."""
    flat = cols.ravel()
    size = cols.shape[1]
    ix = np.argsort(flat, kind='stable')
    parts = np.split(ix, np.flatnonzero(np.diff(flat[ix])) + 1)
    src, dst = [], []
    for rows in parts:
        if len(rows) > 1:
            group = links[rows // size]
            i, j = np.nonzero(group[:, None] != group[None, :])
            if len(i):
                src.append(rows[i])
                dst.append(rows[j])
    shape = (flat.size, flat.size)
    if not src:
        zero = sparse.csr_matrix(shape)
        return zero, zero, dict(matched=0, context=0, edges=0)
    i, j = np.concatenate(src), np.concatenate(dst)
    score = overlap[i // size, j // size]
    maximum = np.zeros(flat.size)
    np.maximum.at(maximum, i, score)
    keep = score == maximum[i]

    def mean(row, col):
        return sparse.csr_matrix((1. / np.bincount(row)[row], (row, col)), shape=shape)

    stats = dict(matched=int(np.unique(i).size), context=int((maximum > 0.).sum()), edges=len(i))
    return mean(i, j), mean(i[keep], j[keep]), stats


def summary(t, links, order, base, near):
    values = t[order].reshape(len(order), -1).T.copy()
    _, group, counts = np.unique(links, return_inverse=True, return_counts=True)
    mass = 1. / (len(counts) * counts[group])
    scores = {}
    for key, weights in [('identity', base), ('context', near)]:
        products = values * (weights @ values)
        by_query = products.reshape(len(t), t.shape[1], len(order)).sum(1)
        scores[key] = np.stack((by_query.mean(0), mass @ by_query), axis=1)
    scores['difference'] = scores['context'] - scores['identity']
    out = {}
    for key, value in scores.items():
        quantile = np.quantile(value[1:], .95, axis=0)
        out[key] = dict(observed=value[0].tolist(), null95=quantile.tolist(),
                        passed=bool(np.all(value[0] > np.maximum(quantile, 0.) + 1.e-12)))
    active = np.abs(t.ravel()) > 0.
    present = active & (base @ active.astype(float) > 0.)
    out['evidence'] = dict(nonzero=int(active.sum()), paired=int(present.sum()),
                           queries=int(present.reshape(t.shape).any(1).sum()))
    return out, scores
