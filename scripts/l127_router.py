"""Learn one rank-one shared bit per atom; encode each side independently."""

import numpy as np
from scipy import sparse

from l1_encode import check
from l123_bias import balance

WIDTH = 64
MIN_GROUPS = 4
SEED = 12702


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.e-12)


def sketch(q, d, encoder):
    rng = np.random.default_rng(SEED)
    directions = rng.standard_normal((encoder.shape[1], WIDTH)).astype('f')
    projection = encoder @ directions
    return unit(q @ projection).astype(float), unit(d @ projection).astype(float)


def orientation(m):
    # Each column is already in human preference order.
    return np.sign(m.sum(1))


def axes(x, y, w):
    cross = x.T @ (y * w[:, None])
    if not np.any(cross):
        return np.zeros(x.shape[1]), np.zeros(y.shape[1])
    u, _, vt = np.linalg.svd(cross, full_matrices=False)
    return u[:, 0], vt[0]


def learn(x, y, edge, group, hits, truth, seed):
    """All arrays entering this routine refer only to training rectangles."""
    rng = np.random.default_rng(seed)
    _, dyad = np.unique(np.sort(edge[:, :2], axis=1), axis=0, return_inverse=True)
    sign = rng.choice([-1., 1.], dyad.max() + 1)[dyad]
    labels = dict(learned=truth, human=np.ones(len(edge)), placebo=sign)
    arms = {k: [] for k in (*labels, 'random')}
    order = np.argsort(hits[:, 1], kind='stable')
    keys, counts = np.unique(hits[:, 1], return_counts=True)
    start = 0
    for key, n in zip(keys, counts):
        ix = hits[order[start:start + n], 0]
        start += n
        if np.unique(group[ix]).size < MIN_GROUPS:
            continue
        i, j, a, b = edge[ix].T
        qs, ds = np.unique(np.r_[i, j]), np.unique(np.r_[a, b])
        q, d = x[i] - x[j], y[a] - y[b]
        weight = balance(group[ix])
        for name in arms:
            if name == 'random':
                u, v = rng.standard_normal((2, x.shape[1]))
            else:
                u, v = axes(q, d, weight * labels[name][ix])
            arms[name].append((key, u, np.median(x[qs] @ u), v, np.median(y[ds] @ v)))
    check(len(arms['learned']) > 0, 'Insufficient support')
    return arms


def encode(matrix, features, rules, query):
    width = matrix.shape[1]
    ids = np.array([r[0] for r in rules])
    check(np.all(np.diff(ids) > 0) and ids.min() >= 0 and ids.max() < width,
          'Duplicate or invalid route')
    pos = 1 if query else 3
    axes = np.array([r[pos] for r in rules])
    cut = np.array([r[pos + 1] for r in rules])
    lookup = np.full(width, -1, dtype=int)
    lookup[ids] = np.arange(len(ids))
    which = lookup[matrix.indices]
    chosen = np.flatnonzero(which >= 0)
    cols = matrix.indices.copy()
    for start in range(0, len(chosen), 8192):
        at = chosen[start:start + 8192]
        rows = np.searchsorted(matrix.indptr, at, side='right') - 1
        arm = which[at]
        z = np.einsum('ij,ij->i', features[rows], axes[arm])
        right = z > cut[arm]
        cols[at[right]] = width + arm[right]
    out = sparse.csr_matrix((matrix.data.copy(), cols, matrix.indptr.copy()),
                            shape=(matrix.shape[0], width + len(ids)))
    out.sort_indices()
    check(out.has_canonical_format and np.array_equal(out.indptr, matrix.indptr), 'Posting drift')
    return out, cols


def match(q, d, pairs):
    out = []
    for start in range(0, len(pairs), 1024):
        i, a = pairs[start:start + 1024].T
        z = q[i].astype(float).multiply(d[a].astype(float))
        out.append(np.asarray(z.sum(1)).ravel())
    return np.concatenate(out)


def alignment(x, y, edge, hits, rules):
    row, key = hits.T
    ids = np.array([r[0] for r in rules])
    take = np.isin(key, ids)
    i, j, a, b = edge[row[take]].T
    where = np.searchsorted(ids, key[take])

    def bit(z, pos, rows):
        axes = np.array([r[pos] for r in rules])
        cut = np.array([r[pos + 1] for r in rules])
        value = np.einsum('ij,ij->i', z[rows], axes[where])
        return (value > cut[where]).astype(int)

    signal = (bit(x, 1, i) - bit(x, 1, j)) * (bit(y, 3, a) - bit(y, 3, b))
    return dict(tested=len(signal), correct=int((signal > 0).sum()),
                reverse=int((signal < 0).sum()))


def subset(hits, pick):
    """Relabel the incident rectangle rows after restricting a split."""
    rows, cols = hits.T
    ok = pick[rows]
    return np.column_stack([(np.cumsum(pick) - 1)[rows[ok]], cols[ok]])
