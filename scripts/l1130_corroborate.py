"""Train a mass-preserving query head on fixed soft document codes."""

import numpy as np

from l1_encode import check
from l1126_cycles import anchored

BASE = ('lexical', 'hard_grid', 'hard', 'soft')
HEADS = ('peak', 'count', 'shuffle', 'exact')
ARMS = BASE + HEADS


def locate(q, keys, hit):
    rows, atom, left, right = hit
    check(q.has_canonical_format and np.all(np.diff(q.indptr) == 64), 'Query layout')
    offsets = np.arange(q.shape[0], dtype=np.int64) * q.shape[1]
    layout = np.repeat(offsets, 64) + q.indices
    want = offsets[keys[rows, 0]] + atom
    slots = np.searchsorted(layout, want)
    check(np.array_equal(layout[slots], want), 'Atom lookup')
    check(np.array_equal(q.data[slots], left), 'Hit amplitude')
    return rows, slots, left.astype(float) * right


def channels(base, path, z):
    rows, slots, value = path
    changes = np.column_stack([np.bincount(rows, value * zk[slots], minlength=len(base)) for zk in z.T])
    return anchored(base, changes)


def encode_query(q, z, coef, ix):
    check(len(coef) == z.shape[1] and min(coef) >= .5 and max(coef) <= 1.5, 'Gain')
    mass = q.data.astype(float)
    scale = 1. + z @ (coef - 1.)
    check(scale.min() >= .5 - 1.e-10 and scale.max() <= 1.5 + 1.e-10, 'Support bound')

    def total(x):
        return x.reshape(-1, 64).sum(1)

    raw = mass * scale
    m = total(mass)
    check(np.max(abs(total(raw) - m)) < 1.e-10, 'Quantization input')
    y = q.copy()
    y.data[:] = raw.astype('e')
    v = y.data.astype(float)
    check(np.isfinite(v).all() and v.min() > 0., 'FP16 support')
    drift = abs(total(v) - m) / m
    move = .5 * total(abs(v - mass)) / m
    return y, dict(moved=float(move[ix].mean()), drift=float(max(drift[ix])),
                   changed=int(np.count_nonzero(move[ix])), queries=len(ix))
