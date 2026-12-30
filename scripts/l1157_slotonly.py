"""Separate learned Q64 membership from learned amplitudes."""

import numpy as np

from l1_encode import check
from l1153_adapt import screen as original
from l1156_projection import ARMS as PREVIOUS

SEED = 115701
RENAME = dict(update='full', reverse='opposite', shuffled='placebo')
STORED = tuple(RENAME.get(k, k) for k in PREVIOUS)
NEW = ('update', 'multi', 'reverse', 'shuffled', 'random')
ARMS = (*STORED, *NEW)


def restore(h, matrix, info):
    x = h.astype(float) - np.asarray(info['mean'])
    y = x @ matrix
    return y * (.01 / np.maximum(info['rms'], np.linalg.norm(y, axis=1) / 3.))[:, None]


def propose(a, values, multi=False):
    check(values.shape == a.shape and a.shape[1] == 16, 'Band')
    old = 7 - np.argsort(values[:, 7::-1], axis=1, kind='stable')
    new = 8 + np.argsort(-values[:, 8:], axis=1, kind='stable')
    row = np.arange(len(a))[:, None]
    move = (a[:, -1:] > 0.) & (values[row, new] > values[row, old])
    if not multi:
        move[:, 1:] = False
    i, j = np.nonzero(move)
    return i, old[i, j], new[i, j]


def displace(action, n):
    i, old, new = action
    offsets = np.random.default_rng(SEED).integers(1, 8, size=(2, n))
    return i, (old + offsets[0, i]) % 8, 8 + (new + offsets[1, i]) % 8


def apply(q, cols, a, action):
    i, old, new = action
    x = q.tolil(copy=True)
    if len(i):
        x[i, cols[i, old]] = 0.
        x[i, cols[i, new]] = a[i, new]
    x = x.tocsr()
    x.eliminate_zeros()
    check((np.diff(x.indptr) == 64).all() and (x.data > 0.).all(), 'Slot count')
    return x


def screen(table, traffic):
    results = original(table, traffic)
    t = table['dual']['arms']
    for name in ARMS:
        if name not in ('token', 'update'):
            results[name] = bool(np.all(np.array(t['update']) > np.array(t[name]) + 1.e-12))
    return results
