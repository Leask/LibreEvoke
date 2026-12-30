"""Centered semantic posting roles with a fixed positive FP16 support."""

import numpy as np

from l1_encode import check
from l123_bias import balance
from l150_calibrated import optimize


def permute(ptr, role, seed):
    out = role.copy()
    rng = np.random.default_rng(seed)
    for start, end in zip(ptr[:-1], ptr[1:]):
        x = out[start:end]
        valid = x < 3
        x[valid] = rng.permutation(x[valid])
    return out


def proportions(doc, role):
    row = np.repeat(np.arange(doc.shape[0]), np.diff(doc.indptr))
    mass = np.zeros((doc.shape[0], 3))
    check(len(role) == doc.nnz and (role <= 4).all(), 'Role mismatch')
    for col in range(3):
        pick = role == col
        mass[:, col] = np.bincount(row[pick], doc.data[pick], minlength=len(mass))
    return mass / np.maximum(1.e-15, mass.sum(1, keepdims=True))


def train(base, z, db, held, joint):
    check(np.abs(z.sum(1)).max() < 1.e-9, 'Non-centered features')
    x = np.column_stack([base, z])
    rows, weights = [], []
    for name in (('ordinary', 'dual') if joint else ('ordinary',)):
        ix = db[name]
        ix = ix[~held[ix[:, 0]]]
        check(not held[ix].any(), 'Fold leak')
        i, j = ix[:, ::2].ravel(), ix[:, 1::2].ravel()
        rows.append(x[i] - x[j])
        weights.append(balance(db['group'][i]))
    return optimize(np.vstack(rows), np.concatenate(weights) / len(weights))


def adjust(doc, role, props, coef, reverse=False):
    check(coef.shape == (3,) and coef.min() >= .25 and coef.max() <= 4., 'Range')
    r = np.repeat(np.arange(doc.shape[0]), np.diff(doc.indptr))
    w = doc.data.astype(float)
    check(np.array_equal(w, w.astype('e')) and w.min() > 0., 'Input')
    bias = props @ coef
    shift = (coef[role.clip(max=2)] - bias[r]) / 16.
    shift[role > 2] = 0.
    if reverse:
        shift *= -1.
    check(np.abs(np.bincount(r, w * shift)).max() < 1.e-9, 'Mass drift')
    a = (w * (1. + shift)).astype('e').astype(float)
    guard = (np.abs(w - a) > .25 * w) | (a <= 0.)
    a[guard] = w[guard]
    check(np.isfinite(a).all() and (a[role > 2] == w[role > 2]).all(), 'Invalid posting')
    change = np.bincount(r, a - w) / np.bincount(r, w)
    out = doc.copy()
    out.data = a
    return out, dict(guard=int(guard.sum()), changed=int((w != a).sum()),
                     max_drift=float(np.abs(change).max()))
