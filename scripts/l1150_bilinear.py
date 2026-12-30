"""Supervise a rank-one interaction while serving independent encodings."""

import numpy as np
from scipy import sparse
import torch

from l1_encode import check
from l127_router import match
from l1147_cone import risk

BASELINES = ('soft', 'lexical', 'hard', 'cone', 'shared')
REAL = ('matched', 'opposite', 'query', 'document', 'shuffled')
DIAG = ('cross', 'negative', 'placebo')
ARMS = (*BASELINES, *REAL, *DIAG)


def masses(x, pos, owner):
    keep = pos >= 0
    val = np.bincount(pos[keep], x.data[keep], minlength=len(owner))
    total = np.bincount(owner, val, minlength=x.shape[0])
    check(val.min() > 0. and len(val) == len(owner), 'Mapped mass')
    return val / total[owner]


def center(u, owner, w):
    avg = np.bincount(owner, w * u)
    return u - avg[owner]


def benefit(base, terms, scale, held):
    _, g = risk(base, terms, scale)
    size = np.linalg.norm(g, axis=0)
    check(size.min() > 0. and not g[held].any(), 'Score gradient')
    return -(g / size).mean(1)


def project(a, h, owner, w, perm=None):
    """Multiply A by centered features without expanding features per hit."""
    if perm is not None:
        check(np.array_equal(owner, owner[perm]), 'Item permutation')
        h = h[perm]
    n = len(owner)
    rows = np.arange(n)
    select = sparse.csr_matrix((np.ones(n), (rows, owner)), shape=(n, int(owner.max()) + 1))
    means = select.T.multiply(w[None, :]).tocsr().astype('f') @ h
    return a.astype('f') @ h - (a @ select).astype('f') @ means


def solve(a, q, d, perm=None):
    hq, oq, wq = q
    hd, od, wd = d
    # Only the small query matrix and contracted result need be dense.
    y = project(a, hd, od, wd, perm).astype(float)
    x = project(sparse.eye(len(oq), format='csr'), hq, oq, wq).astype(float)
    k = x.T @ y
    left, s, right = np.linalg.svd(k, full_matrices=False)
    u, v = left[:, 0], right[0]
    sign = 1. if u[np.argmax(abs(u))] >= 0. else -1.
    check(s[0] > 0. and abs(u @ k @ v - s[0]) <= 1.e-8 * s[0], 'SVD')
    return sign * u, sign * v, [float(t) for t in s[:2]]


def response(f, vector, perm=None):
    h = f[0]
    v = torch.as_tensor(vector.copy(), dtype=h.dtype, device=h.device)
    u = (h @ v).cpu().numpy().astype(float)
    return u if perm is None else u[perm]


def signed(x, pos, owner, w, u):
    a = .25 * center(np.tanh(u), owner, w)
    change = np.r_[a, 0.][pos]
    check(pos.min() >= -1 and abs(change).max() <= .50000001, 'Change')
    delta = x.data.astype(float) * change
    check((np.diff(x.indptr) > 0).all(), 'Empty item')
    err = float(np.max(abs(np.add.reduceat(delta, x.indptr[:-1]))))
    check(err < 1.e-10, 'Mass')
    both, moved = [], []
    for sign in (1, -1):
        out = x.copy()
        out.data[:] = (x.data + sign * delta).astype('e')
        check(out.data.min() > 0 and np.isfinite(out.data).all(), 'Lost support')
        diff = abs(out.data.astype(float) - x.data)
        moved.append([int((diff > 0.).sum()), float(diff.sum())])
        both.append(out)
    return both, dict(moved=moved, drift=err, slots=x.nnz)


def corners(q, d, keys, lex):
    plus, minus = q
    a, b = d
    pp, mm, pm, mp = (lex + match(x, y, keys)
                      for x, y in [(plus, a), (minus, b), (plus, b), (minus, a)])
    product = .25 * (pp + mm - pm - mp)
    qmain = .25 * (pp - mm + pm - mp)
    dmain = .25 * (pp - mm - pm + mp)
    dq = (plus.astype(float) - minus.astype(float)) * .5
    dd = (a.astype(float) - b.astype(float)) * .5
    check(np.max(abs(match(dq, dd, keys) - product)) < 1.e-10, 'Interaction')
    return (pp, mm), (pm, mp), product, qmain, dmain


def choose(pair, terms, scale):
    values = [float(risk(score, terms, scale, False)[0].mean()) for score in pair]
    which = int(np.argmin(values))
    return pair[which], dict(selected=which, losses=values)


def screen(table):
    t = table['dual']['arms']
    rank, sanity = {}, {}
    for name in (*BASELINES, *REAL[1:]):
        rank[name] = bool(np.all(np.array(t['matched']) > np.array(t[name]) + 1.e-12))
    for name in ('soft', 'negative', 'placebo'):
        sanity[name] = bool(np.all(np.array(t['cross'])[:, ::2] > np.array(t[name])[:, ::2] + 1.e-12))
    for name in ('ordinary', 'agree'):
        a = table[name]['arms']
        rank[name] = all(np.all(np.array(a['matched'][0]) + 1.e-12 >= a[k][0]) for k in ('soft', 'lexical'))
        sanity[name] = bool(a['cross'][0][2] + 1.e-12 >= a['soft'][0][2])
    return dict(student=rank, diagnostic=sanity)
