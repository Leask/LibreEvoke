"""One peer and one pair of probes per document; no human grades in mining."""

import numpy as np
from scipy import sparse

from l1_encode import check
from l136_imprint import budget, dense_row, move

SEED = 14101
ARMS = ('learned', 'peer', 'query', 'both', 'scrambled', 'student', 'transductive')


def nearest(d):
    norm = np.sqrt(np.asarray(d.multiply(d).sum(1)).ravel())
    z = sparse.diags(1. / norm) @ d
    rows = []
    for i in range(0, d.shape[0], 128):
        x = (z[i:i + 128] @ z.T).toarray()
        r = np.arange(len(x))
        x[r, r + i] = -np.inf
        rows.extend(x.argmax(1))
    peer = np.asarray(rows)
    check((peer != np.arange(len(peer))).all(), 'Self match')
    return peer


def mine(scores, allowed, peer):
    """A best distinct assignment uses each column's top or second place."""
    check(len(allowed) >= 2 and len(np.unique(allowed)) == len(allowed), 'Bank')
    x = scores[allowed].copy()
    a = np.arange(len(peer))
    first = x.argmax(0)
    best = x[first, a]
    x[first, a] = -np.inf
    second = x.argmax(0)
    cost = best - x[second, a]
    duplicate = first == first[peer]
    swap = cost < cost[peer]
    i = np.where(duplicate & swap, second, first)
    j = np.where(duplicate & ~swap, second[peer], first[peer])
    check((i != j).all(), 'Duplicate match')
    return np.sort(allowed[np.column_stack([i, j])], axis=1)


def signal(scores, pair, peer):
    a = np.arange(len(peer))
    i, j = pair.T
    return np.column_stack((scores[i, a] - scores[i, peer], scores[j, peer] - scores[j, a]))


def update(q, d, source, target, pair, peer, ties, flip):
    u = signal(target, pair, peer)
    y = np.sign(u.sum(1)) * flip
    active = (y != 0.) & (signal(source, pair, peer) * y[:, None] <= 0.).any(1)
    w, row, col = dense_row(d)
    diff = (q[pair[:, 0]] - q[pair[:, 1]]).tocsr()
    g = np.zeros_like(w)
    g[row, col] = np.asarray(diff[row, d.indices]).ravel()
    g *= y[:, None]
    step = move(w, g, ties, budget(w))
    step[~active | ~(g != 0.).any(1)] = 0.
    code = d.copy()
    code.data += step[row, col]
    return code, int(active.sum()), int((step != 0.).any(1).sum())
