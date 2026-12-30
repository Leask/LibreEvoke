"""Cross-column transfer, keeping query-independent evidence fixed."""

import numpy as np
from scipy.linalg import solve_triangular

from l1_encode import check
from l1109_jointgrad import center, similarities
from l1110_responsemap import HEADS as BASE, choose as original, contract

SEED = 111201
HEADS = BASE + ('raw', 'diagonal', 'scrambled')
ARMS = HEADS + ('remove', 'neighbor')
TRANSFER = ('learned', 'scrambled', 'permuted', 'pressure')


def basis(weight):
    x = weight.astype(float)
    x -= x.mean(0)
    chol = np.linalg.cholesky(x.T @ x)
    u = solve_triangular(chol, x.T, lower=True).T
    check(np.allclose(u.T @ u, np.eye(x.shape[1]), atol=1.e-9), 'Orthonormality')
    return np.ascontiguousarray(u)


def shuffled(df, seed):
    order = np.arange(len(df))
    keys = np.frexp(df.astype(float))[1]
    rng = np.random.default_rng(seed)
    for v in np.unique(keys):
        idx = np.flatnonzero(keys == v)
        order[idx] = rng.permutation(idx)
    check(np.array_equal(keys[order], keys), 'DF buckets')
    return order


def transfer(kernel, y, slots, u, residual):
    # Only the queried coordinates are needed from each projected row.
    z = y @ u
    h = kernel @ z
    projected = np.empty_like(residual)
    leverage = np.einsum('ij,ij->i', u, u)
    for start in range(0, len(slots), 32):
        sl = slice(start, start + 32)
        projected[sl] = np.einsum('ij,ikj->ik', h[sl], u[slots[sl]])
    own = residual * leverage[slots]
    return projected, projected - own


def operator(kernel, y, slots, u, perm, order):
    raw, prior, switched = contract(kernel, y, slots, perm)
    residual = raw - prior
    real, other = transfer(kernel, y, slots, u, residual)
    alt, null = transfer(kernel, y, slots, u[order], residual)
    mixed, shuffled_queries = transfer(kernel[:, perm], y, slots, u, switched - prior)
    return (prior + real, prior, prior + mixed, raw, prior + (real - other), prior + alt), (
        other, null, shuffled_queries)


def pressure(kernel, y, slots, u, perm, prior):
    raw, bias, _ = contract(kernel, y, slots, perm)
    x, off = transfer(kernel, y, slots, u, raw - bias)
    return prior + x, off


def choose(u, v, g, df, extra):
    out = original(u, v, g[:len(BASE)], df, extra)
    for name, values in zip(HEADS[len(BASE):], g[len(BASE):], strict=True):
        out[name] = []
        if len(values) and values.max() > 0.:
            j = values.argmax()
            out[name] = [(int(u[j]), int(v[j]))]
    return out


def partial(off, prior, gold, u):
    a = center(np.vstack((off, gold, prior)), u)
    axis = a[-1]
    residual = a[:-1].copy()
    norm = axis @ axis
    if norm > 1.e-20:
        residual -= np.outer(residual @ axis / norm, axis)
    return np.stack([similarities(r, residual[-1]) for r in residual[:-1]])


def evidence(full, outside):
    views = [np.array(x) for x in (full['avg'], full['macro'], outside['avg'])]
    return all((x[0] > np.maximum(0., x[1:].max(0))).all() for x in views)


def screen(full, outside, tables, big, history):
    views = [np.array(x) for x in (full['avg'], full['macro'], outside['avg'])]
    signal = all((x[0, :2] > np.maximum(0., x[1:, :2].max(0))).all() for x in views)
    dual = tables['dual']['arms']
    rank = all(x > y for key in (*ARMS[1:], 'lexical')
               for x, y in zip(dual['learned'], dual[key], strict=True))
    other = all(dual['learned'][i] - big['learned'][i] > dual['lexical'][i] - big['lexical'][i]
                for i in (0, 1))
    retain = all(tables[k]['arms']['learned'][i] >= tables[k]['arms']['lexical'][i]
                 for k in ('ordinary', 'agree') for i in (0, 2))
    exposure = sum(x['learned']['test'] for x in history.values()) <= 0
    return dict(signal=signal, rank=rank, outside=other, retain=retain, exposure=exposure)
