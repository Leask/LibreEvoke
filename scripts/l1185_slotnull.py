"""Exact expectations over document-consistent conditional slot draws."""

import numpy as np

from l1_encode import check
from l127_router import match
from l1169_slotbounds import expand, inward
from l1170_slotpack import edit
from l1172_slotaxes import weights

ARMS = ('original', 'uniform', 'other', 'pattern')
FIELDS = ('ordinary', 'dual', 'net', 'agree')
SCOPES = ('all', 'linked', 'outside', 'outside_linked')


def distributions(ids, columns, actual, same):
    p = np.zeros((len(columns), len(ARMS)))
    p[:, 0] = columns == actual[ids]
    check(np.all(np.bincount(ids, p[:, 0]) == 1), 'Original location')
    p[:, 1] = 1.
    p[:, 2] = (p[:, 0] == 0.) | (np.bincount(ids)[ids] == 1)
    p[:, 3] = same
    check((p[:, 3] >= p[:, 0]).all(), 'Missing pattern')
    for v in p.T:
        v /= np.bincount(ids, v)[ids]
    return p


def bank(q, doc, peak, keys, take, lex, scores, actions):
    held = np.unique(keys[take, 1])
    fixed = actions['eligible']
    active = fixed != 0
    chosen = held[active]
    sign = np.sign(fixed[active])
    original = np.abs(fixed[active]) - 1
    ix, pos = expand(doc.indptr, chosen)
    ids, slot = ix[peak[pos]], pos[peak[pos]]
    cols = doc.indices[slot]
    start = np.r_[0, np.bincount(ids).cumsum()]
    groups = np.diff(start)
    check(len(groups) == len(chosen) and (groups > 0).all(), 'Unrepresented document')
    offsets = np.arange(len(slot)) - start[ids]
    items = chosen[ids]
    ordered = np.flatnonzero(take)
    ordered = ordered[np.argsort(keys[ordered, 1])]
    ptr = np.r_[0, np.bincount(keys[ordered, 1], minlength=doc.shape[0]).cumsum()]
    base = scores['live']
    native = scores['eligible']
    width = np.ones(doc.shape[0], int)
    width[chosen] = groups
    y = np.repeat(base[:, None], width.max(), axis=1)
    same = np.ones(len(slot), bool)
    diff = np.zeros(len(slot), bool)
    for j in range(0, len(slot), 2048):
        sl = slice(j, j + 2048)
        owners, direction = items[sl], sign[ids[sl]]
        step = direction * inward(doc.data[slot[sl]].astype(float), np.inf, direction)
        mat = edit(doc[owners], list(zip(range(len(owners)), cols[sl], direction, step)))
        i, where = expand(ptr, owners)
        k = ordered[where]
        values = lex[k] + match(q, mat, np.c_[keys[k, 0], i])
        y[k, offsets[i + j]] = values
        np.logical_and.at(same, i + j, (values != base[k]) == (native[k] != base[k]))
        np.logical_or.at(diff, i + j, values != native[k])
    for name, raw in actions.items():
        check(np.array_equal(np.sign(raw), np.sign(fixed)), 'Changed sign')
        loc = np.flatnonzero(cols == np.abs(raw[active][ids]) - 1)
        check(np.array_equal(ids[loc], np.arange(len(chosen))), 'Action support')
        choice = np.zeros(doc.shape[0], int)
        choice[chosen] = offsets[loc]
        check(np.array_equal(y[ordered, choice[keys[ordered, 1]]], scores[name][ordered]), 'Replay')
    mass = distributions(ids, cols, original, same)
    p = np.zeros((doc.shape[0], width.max(), len(ARMS)))
    p[:, 0] = 1.
    p[items, offsets] = mass
    check(np.allclose(p.sum(1), 1., rtol=0., atol=1.e-12), 'Mass')
    visible = np.bincount(keys[take & (native != base), 1], minlength=doc.shape[0])[chosen] > 0
    alt = np.bincount(ids[same], minlength=len(chosen)) > 1
    real = np.bincount(ids[same & diff], minlength=len(chosen)) > 0
    stats = dict(n=len(chosen), visible=int(visible.sum()), alt=int(alt.sum()),
                 visible_alt=int((alt & visible).sum()), real=int(real.sum()))
    return y, width, p, stats


def integrate(rows, keys, base, y, width, p, dual):
    # Collapse the zero-change cases before expanding the Cartesian product.
    items = keys[rows, 1]
    first = items == items[:, :1]
    check((~first[:, 1]).all() and (first | (items == items[:, 1:2])).all(), 'Endpoints')
    check(((first[:, ::2] != first[:, 1::2])).all(), 'Pair order')
    shape = width[items[:, :2]]
    out = np.zeros((len(rows), len(ARMS), 1 + int(dual)))
    used = np.any(y != base[:, None], axis=1)
    idx = np.flatnonzero(used[rows].any(1))
    sizes, group = np.unique(shape[idx], axis=0, return_inverse=True)
    for g, (a, b) in enumerate(sizes):
        loc = idx[group == g]
        for j in range(0, len(loc), 128):
            r = loc[j:j + 128]
            pair = rows[r]
            win = np.ones((len(r), a, b), bool)
            loss = win.copy()
            for c in range(0, rows.shape[1], 2):
                x = np.where(first[r, c], pair[:, c], pair[:, c + 1])
                z = np.where(first[r, c], pair[:, c + 1], pair[:, c])
                gap = y[x, :a, None] - y[z, None, :b]
                gap *= np.where(first[r, c], 1., -1.)[:, None, None]
                win &= gap > 0.
                loss &= gap < 0.
            old = base[pair[:, ::2]] - base[pair[:, 1::2]]
            zero = (old > 0.).all(1).astype(int)
            both = p[items[r, 0], :a, None, :] * p[items[r, 1], None, :b, :]
            out[r, :, 0] = np.einsum('rijk,rij->rk', both, win) - zero[:, None]
            if dual:
                out[r, :, 1] = (out[r, :, 0] - np.einsum('rijk,rij->rk', both, loss)
                                + (old < 0.).all(1)[:, None])
    return out


def audit(db, paired, keys, take, scores, y, width, p):
    blocks = []
    for j, rows in enumerate((db['ordinary'], db['dual'], paired['agree'][0])):
        group = db['group'][rows[:, 0]]
        block = db['block'][rows[:, 0]]
        wt = np.hstack([weights(group, db['links'], v) for v in (block >= 0, block != 0)])
        sel = take[rows[:, 0]]
        check(take[rows[sel]].all(), 'Mixed scope')
        dy = integrate(rows[sel], keys, scores['live'], y, width, p, j == 1)
        blocks.append(np.einsum('ik,iaj->akj', wt[sel], dy))
    return np.concatenate(blocks, axis=2)
