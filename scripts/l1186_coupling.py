"""Shared-ID priority nulls and actual endpoint interactions."""

import numpy as np

from l1_encode import check
from l1169_slotbounds import expand
from l1172_slotaxes import weights
from l1174_signcredit import value
from l1184_setchoice import NEW

ACTUAL = ('eligible', *NEW)
ARMS = (*ACTUAL, 'independent', 'shared')
FIELDS = ('w', 'p', 'single_w', 'single_p', 'interaction_w', 'interaction_p')


def priority(a, b):
    shared = a[:, None] == b[None, :]
    private_a = ~shared.any(1)
    private_b = ~shared.any(0)
    union = len(a) + private_b.sum()
    prob = (shared + private_a[:, None] / len(b) + private_b[None, :] / len(a)) / union
    check((np.abs(prob.sum(1) - 1. / len(a)) < 1.e-12).all(), 'Left marginal')
    check((np.abs(prob.sum(0) - 1. / len(b)) < 1.e-12).all(), 'Right marginal')
    return prob


def actual(first, base, pred):
    def change(left, right):
        return value(left, right, first, True) - value(base, base, first, True)

    joint = change(pred, pred)
    direct = change(pred, base) + change(base, pred)
    return np.c_[joint, direct, joint - direct]


def draws(rows, keys, first, base, sm, y, width, cols):
    out = np.zeros((2, len(rows), 6))
    for t, pair in enumerate(rows):
        d, e = keys[pair[:2], 1]
        a, b = width[d], width[e]
        side = first[t]
        x = y[pair[side], :a].T
        z = y[pair[~side], :b].T
        if not (np.any(x != base[t, side]) or np.any(z != base[t, ~side])):
            continue
        orient = np.where(side[::2], 1., -1.)

        def change(l, r):
            gap = (l - r) * orient
            w = (gap > 0.).all(-1).astype(int)
            p = w - (gap < 0.).all(-1)
            return np.stack([w, p], axis=-1) - sm[t]

        dy = change(x[:, None, :], z[None, :, :])
        one = change(x, base[t, ~side]).mean(0) + change(base[t, side], z).mean(0)
        mass = priority(cols[d, :a], cols[e, :b])
        joint = np.array([dy.mean((0, 1)), np.einsum('ij,ijk->k', mass, dy)])
        out[:, t, :2] = joint
        out[:, t, 2:4] = one
        out[:, t, 4:] = joint - one
    return out


def study(db, keys, doc, peak, take, scores, actions, y, width):
    full = db['dual']
    group = db['group'][full[:, 0]]
    block = db['block'][full[:, 0]]
    wt = np.hstack([weights(group, db['links'], mask) for mask in (block >= 0, block != 0)])
    select = take[full[:, 0]]
    rows = full[select]
    check(take[rows].all(), 'Mixed fold')
    chosen = np.unique(keys[take, 1])[actions['eligible'] != 0]
    ix, pos = expand(doc.indptr, chosen)
    ids, slot = ix[peak[pos]], pos[peak[pos]]
    start = np.r_[0, np.bincount(ids).cumsum()]
    check(np.array_equal(np.diff(start), width[chosen]), 'Option order')
    cols = np.full((doc.shape[0], width.max()), -1, np.int32)
    cols[chosen[ids], np.arange(len(slot)) - start[ids]] = doc.indices[slot]
    items = keys[rows, 1]
    first = items == items[:, :1]
    check((first[:, ::2] != first[:, 1::2]).all(), 'Orientation')
    check(np.all(first | (items == items[:, 1:2])), 'Mixed item')
    base = scores['live'][rows]
    sm = value(base, base, first, True)
    simulated = draws(rows, keys, first, base, sm, y, width, cols)
    real = [actual(first, base, scores[k][rows]) for k in ACTUAL]
    all_rows = np.concatenate((real, simulated), axis=0)
    table = np.einsum('ik,aij->akj', wt[select], all_rows)
    gross = np.abs(simulated[1, :, 0] - simulated[0, :, 0]).sum()
    return table, float(gross)
