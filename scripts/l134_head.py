"""Linearized query score derivatives and component-balanced direction fits."""

import numpy as np
from scipy import sparse

from l1_encode import check
from l123_run import margins

SEED = 13401
ARMS = ('learned', 'ordinary', 'dual', 'flipped', 'ablated', 'idf', 'opposite')


def feature_bank(q, slot, train, docs):
    check(train.sum() > 10 and len(docs.data) and (q > 0).all(), 'Reference size')
    n = docs.shape[1]
    size = len(q)
    df = np.bincount(docs.indices, minlength=n)
    freq = np.bincount(slot[train].ravel(), minlength=n)
    means = np.bincount(docs.indices, docs.data.astype(float), minlength=n)
    means /= np.maximum(df, 1)
    weights = q / np.linalg.norm(q, axis=1, keepdims=True)
    col = slot.ravel()
    row = np.repeat(np.arange(size), q.shape[1])
    bank = sparse.csr_matrix((weights.ravel(), (row, col)), shape=(size, n))
    check(bank.nnz == len(col), 'Repeated slot')
    sim = (bank @ bank[train].T).toarray()
    sim[np.flatnonzero(train), np.arange(train.sum())] = -np.inf
    neighbors = np.argsort(-sim, kind='stable', axis=1)[:, :10]
    ids = np.flatnonzero(train)[neighbors]
    check((train[ids] & (ids != np.arange(size)[:, None])).all(), 'Invalid peer')
    votes = np.zeros_like(q)
    for ix in ids.T:
        h = bank[ix[:, None], slot]
        if hasattr(h, 'toarray'):
            h = h.toarray()
        votes += np.asarray(h) > 0.
    other = train[:, None].astype(int)
    x = np.stack([q / q.mean(1, keepdims=True),
                  np.log((docs.shape[0] + 1.) / (1. + df[slot])),
                  means[slot], (1. + freq[slot] - other) / (train.sum() + 1. - other),
                  (votes + 1.) / 11.], axis=2)
    x -= np.sum(x * q[:, :, None], axis=1, keepdims=True) / q.sum(1)[:, None, None]
    sd = np.sqrt(np.mean(x[train] ** 2, axis=(0, 1)))
    return x / np.maximum(1.e-8, sd)


def moments(jac, ix, group, target=None):
    x = margins(jac, ix).sum(1)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    x /= np.where(norm > 0., norm, 1.)
    _, label, n = np.unique(group, return_inverse=True, return_counts=True)
    w = 1. / (n[label] * len(n))
    return (x.T * w) @ x, x.T @ (w if target is None else w * target)


def coefficients(jac, dual, regular, group, qi):
    dyads = np.sort(qi[dual[:, ::2]], axis=1)
    unique, idx = np.unique(dyads, axis=0, return_inverse=True)
    signs = np.random.default_rng(SEED).choice([-1., 1.], len(unique))[idx]
    full = moments(jac, dual, group[dual[:, 0]])
    flip = moments(jac, dual, group[dual[:, 0]], signs)
    gen = moments(jac, regular, group[regular[:, 0]])

    def solve(first, ratio):
        g, b = [ratio * u + (1. - ratio) * v for u, v in zip(first, gen)]
        return np.linalg.solve(g + .1 * np.eye(len(g)), b)

    w = solve(full, .75)
    return dict(learned=w, ordinary=solve(full, 0.), dual=solve(full, 1.),
                flipped=solve(flip, .75), opposite=-w)


def train(x, profile, q, qi, dual, ordinary, group):
    jac = np.einsum('ij,ijk->ik', x * q[qi], profile[qi])
    weights = coefficients(jac, dual, ordinary, group, qi)
    ablated = coefficients(jac[:, :-1], dual, ordinary, group, qi)['learned']
    weights.update(ablated=np.r_[ablated, 0.], idf=np.eye(5)[1])
    return weights
