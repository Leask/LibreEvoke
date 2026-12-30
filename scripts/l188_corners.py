"""An exact within-rectangle accounting of the expected context signal."""

from math import comb

import numpy as np
import torch

from l1_encode import check
from l123_bias import balance
from l168_gate import contributions
from l169_side import query_terms
from l187_kernel import center, context, signed

PARTS = ('one', 'row', 'column', 'shared', 'residual')


def products(q, d, query, doc, keys, hit, device):
    row, col = hit[:2]
    _, a, impact = query_terms(q, query[0], keys, hit)
    _, b, _ = contributions(d, doc[0], keys, hit)
    left = center(*context(q, *query, device))
    right = center(*context(d, *doc, device))
    batches = []
    for start in range(0, len(a), 16384):
        s = slice(start, start + 16384)
        i, j = [torch.as_tensor(x[s], device=device, dtype=torch.long) for x in (a, b)]
        batches.append(signed(left, right, i, j))
    value = torch.cat(batches).cpu().numpy()
    value[(a < 0) | (b < 0)] = 0.
    ids = np.argsort(row, kind='stable')
    ptr = np.r_[0, np.bincount(row, minlength=len(keys)).cumsum()]
    return ptr, col[ids], impact[ids], value[ids]


def split(y):
    check(y.shape[1:] == (2, 2) and (y >= 0.).all(), 'Grid')
    total = y.sum((1, 2), keepdims=True)
    approx = y.sum(1, keepdims=True) * y.sum(2, keepdims=True) / np.where(total > 0., total, 1.)
    residual = y - approx
    for axis in (1, 2):
        check(np.allclose(residual.sum(axis), 0., atol=1.e-11), 'Margin')
    return approx, residual


def classes(code):
    out = np.full(len(code), -1, dtype=int)
    for i, bits in enumerate(((1, 2, 4, 8), (3, 12), (5, 10), (15,))):
        out[np.isin(code, bits)] = i
    check((out >= 0).all(), 'Nonseparable support')
    return out


def partition(rows, signals, coef, norm):
    ptr, atom, impact, corr = signals
    counts = np.zeros(4, dtype=np.int64)
    masses = np.zeros(4)
    out = np.zeros((len(rows), 4, 5))
    for start in range(0, len(rows), 512):
        ix = rows[start:start + 512].ravel()
        sizes = ptr[ix + 1] - ptr[ix]
        cell = np.repeat(np.arange(len(ix)), sizes)
        ind = ptr[ix[cell]] + np.arange(len(cell)) - (sizes.cumsum() - sizes)[cell]
        pair = cell // 4
        key = (pair.astype(np.int64) << 32) + atom[ind]
        _, rev = np.unique(key, return_inverse=True)
        kind = classes(np.bincount(rev, 1 << (cell % 4)).astype(int))
        counts += np.bincount(kind, minlength=4)
        local = kind[rev]
        orig = impact[ind]
        masses += np.bincount(local, orig, minlength=4)
        new = orig * (1. + corr[ind].astype(float)) / norm[ix[cell]]
        change = (new - orig) * coef[ix[cell]]
        dst = out[start:start + 512].reshape(-1, 5)
        np.add.at(dst, (cell, local), change)
        both = local == 3
        if both.any():
            _, r = np.unique(rev[both], return_inverse=True)
            where = (r, cell[both] % 4)
            grid = np.zeros((both.sum() // 4, 4))
            grid[where] = new[both]
            _, extra = split(grid.reshape(-1, 2, 2))
            delta = extra.reshape(-1, 4)[where] * coef[ix[cell[both]]]
            np.add.at(dst[:, 3], cell[both], -delta)
            np.add.at(dst[:, 4], cell[both], delta)
    return out, counts, masses


def outcomes(values, reverse):
    m = values[:, ::2] - values[:, 1::2]
    if reverse:
        m[:, 1] *= -1.
    win = (m > 0.).all(1)
    return np.c_[win, win.astype(int) - (m < 0.).all(1)].astype(float)


def attribution(base, delta, reverse):
    n = len(PARTS)
    select = np.arange(2 ** n)[:, None] >> np.arange(n) & 1
    values = np.stack([outcomes(base + delta @ mask, reverse) for mask in select])
    out = np.zeros((n, len(base), 2))
    for j in range(n):
        for i in np.flatnonzero(select[:, j] == 0):
            out[j] += (values[i + (1 << j)] - values[i]) / (n * comb(n - 1, int(select[i].sum())))
    check(np.allclose(out.sum(0), values[-1] - values[0]), 'Attribution')
    without = np.stack([values[-1] - values[-1 - (1 << j)] for j in range(n)])
    return values[0], values[-1], out, without


def summary(rows, signals, base, end, coef, norm, db, reverse):
    check((db['block'][rows] == db['block'][rows[:, :1]]).all(), 'Block')
    delta, counts, masses = partition(rows, signals, coef, norm)
    check(np.allclose(base[rows] + delta.sum(2), end[rows], rtol=0., atol=1.e-10), 'Row replay')
    old, new, attr, drop = attribution(base[rows], delta, reverse)
    check(np.array_equal(new, outcomes(end[rows], reverse)), 'Outcome drift')
    f = db['block'][rows[:, 0]]
    w = balance(db['group'][rows[:, 0]])
    parts = {k: dict(pooled=v.sum(0).tolist(), component=(w @ v).tolist(),
                     remove=d.sum(0).tolist(),
                     folds={str(j): v[f == j].sum(0).tolist() for j in np.unique(f)})
             for k, v, d in zip(PARTS, attr, drop, strict=True)}
    return dict(n=len(rows), old=old.sum(0).tolist(), new=new.sum(0).tolist(),
                mass=masses.tolist(), atoms=counts.tolist(), parts=parts)
