"""Fold-local one-swap regression. No label inputs to the decision rule."""

import numpy as np

from l1_encode import check

SEED = 110101
ARMS = ('learned', 'permuted', 'neighbor', 'remove')


def context(q, weak, extra, dictionary):
    old = q.indices.reshape(-1, 64)
    mass = q.data.reshape(-1, 64).astype(float).copy()
    np.put_along_axis(mass, weak, 0., axis=1)
    w = dictionary.astype(float)
    w /= np.linalg.norm(w, axis=1, keepdims=True).clip(min=1.e-10)
    # An anchor defined only by the unchanged 48 atoms.
    anchor = q.copy().astype(float)
    anchor.data = mass.ravel()
    h = anchor @ w
    h /= np.linalg.norm(h, axis=1, keepdims=True).clip(min=1.e-10)
    out = np.take_along_axis(old, weak, axis=1)
    return w, h, out


def features(i, cols, weight, extra, values, stats, w, anchor):
    df, mean = stats
    a = cols[i]
    b = extra[i]
    u, v = np.where((df[a, None] >= df[b]) & (df[b] > 0) & (values[i] > 0.))
    if not len(u):
        return None

    def slot(ids, mass):
        return np.column_stack((np.arange(len(ids)) / len(ids), mass / weight[i, 0],
                                np.log1p(df[ids]), mean[ids], w[ids] @ anchor[i]))

    left, right = slot(a, weight[i]), slot(b, values[i])
    cos = w[a] @ w[b].T
    z = np.column_stack((left[u], right[v], cos[u, v]))
    x, y = np.triu_indices(z.shape[1])
    return u, v, np.column_stack((z, z[:, x] * z[:, y]))


def utility(base, ix, partner, old, new, u, v):
    if not len(ix):
        return np.zeros((2, len(u)))
    l, r = ix.T
    before = base[l] - base[r]
    after = before[:, None] - (old[l] - old[r])[:, u] + (new[l] - new[r])[:, v]
    win = (after > 0.).astype(float) - (before[:, None] > 0.)
    if partner is None:
        return np.stack([win.mean(0), np.zeros(len(u))])
    loss = (after < 0.).astype(float) - (before[:, None] < 0.)
    dw = ((partner[:, None] > 0.) * win).mean(0)
    dl = ((partner[:, None] < 0.) * loss).mean(0)
    return np.stack([dw, dw - dl])


def fit(samples, seed=SEED):
    rng = np.random.default_rng(seed)
    width = samples[0][0].shape[1]
    sx, sy = np.zeros(width), np.zeros(2)
    xx, xy = np.zeros((width, width)), np.zeros((width, 2))
    supply = np.zeros(3, dtype=int)
    for x, y in samples:
        targets = np.column_stack((y, rng.permutation(y)))
        sx += x.mean(0)
        sy += targets.mean(0)
        xx += x.T @ x / len(x)
        xy += x.T @ targets / len(x)
        supply += [(y > 0.).sum(), (y < 0.).sum(), (y == 0.).sum()]
    n = len(samples)
    mx, my = sx / n, sy / n
    cov = xx / n - np.outer(mx, mx)
    scale = np.sqrt(np.diag(cov).clip(min=1.e-12))
    gram = cov / np.outer(scale, scale)
    rhs = (xy / n - np.outer(mx, my)) / scale[:, None]
    beta = np.linalg.solve(gram + .01 * np.eye(width), rhs) / scale[:, None]
    check(np.isfinite(beta).all(), 'Invalid fit')
    return beta, my - mx @ beta, supply.tolist()


def decide(actions, df, ids, beta, intercept):
    u, v, x = actions
    pred = x @ beta + intercept
    out = {k: [] for k in ARMS}
    for j, arm in enumerate(('learned', 'permuted')):
        best = int(pred[:, j].argmax())
        if pred[best, j] <= 0.:
            continue
        a, b = int(u[best]), int(v[best])
        out[arm] = [(a, b)]
        if arm == 'learned':
            out['remove'] = [(a, b)]
            other = v[(u == a) & (v != b)]
            if len(other):
                order = np.lexsort((ids[other], np.abs(df[ids[other]] - df[ids[b]])))
                b = int(other[order[0]])
            out['neighbor'] = [(a, b)]
    return out
