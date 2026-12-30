"""Trace the frozen ridge response back to training-token sources."""

import numpy as np
from scipy.linalg import solve

from l1_encode import check
from l1153_adapt import STEP

ARMS = ('live', 'full', 'own', 'omit', 'external', 'restored')


def group_ids(keys, links, n):
    out = np.full(n, -1, dtype=np.int64)
    out[keys[:, 0]] = links
    check(np.all(out >= 0) and np.array_equal(out[keys[:, 0]], links), 'Query spans links')
    return out


def diagonal(left, x, z, ids, train):
    """Calculate block diagonal action without a quadratic kernel."""
    index = np.flatnonzero(train)
    index = index[np.argsort(ids[index], kind='stable')]
    result = np.zeros_like(x, dtype=float)
    for ix in np.split(index, np.flatnonzero(np.diff(ids[index])) + 1):
        if len(ix) < x.shape[1]:
            result[ix] = (left[ix] @ x[ix].T) @ z[ix]
        else:
            result[ix] = left[ix] @ (x[ix].T @ z[ix])
    return result


def bounded(y, normalizer):
    return y * (STEP / np.maximum(normalizer, np.linalg.norm(y, axis=1) / 3.))[:, None]


def decompose(h, grad, train, owner, links, matrix, info):
    check(not grad[~train].any(), 'Held source')
    for ids in [owner, links]:
        check(not np.intersect1d(ids[train], ids[~train]).size, 'Cross-boundary block')
    x = h.astype(float) - np.asarray(info['mean'])
    z = grad.astype(float)
    gram = x[train].T @ x[train]
    gram.flat[::len(gram) + 1] += info['penalty']
    right = x[train].T @ z[train]
    error = np.linalg.norm(gram @ matrix - right) / np.linalg.norm(right)
    check(error < 1.e-8, 'Normal equation')
    left = solve(gram, x.T, assume_a='pos').T
    raw = x @ matrix
    norm = float(info['rms'])
    check(np.isclose(np.sqrt(np.mean(np.sum(raw[train] ** 2, axis=1))), norm,
                     atol=0., rtol=1.e-10), 'Step scale')
    own = diagonal(left, x, z, owner, train)
    linked = diagonal(left, x, z, links, train)
    external = raw - linked
    dot = float(np.sum(raw * z))
    energy = float(np.sum(raw[train] ** 2))
    check(dot > 0. and energy > 0., 'Missing training signal')
    metrics = {}
    for k, y in [('own', own), ('peer', linked - own), ('external', external)]:
        metrics[k] = dict(dot=float(np.sum(y * z) / dot),
                          energy=float(np.sum(y[train] ** 2) / energy))
    check(np.isclose(sum(m['dot'] for m in metrics.values()), 1.), 'Accounting')
    ratio = np.sqrt(metrics['external']['energy'])
    check(ratio > 0., 'No external sources')
    # Counterfactuals are defined only for the training complement.
    shifts = dict(full=bounded(raw, norm), own=bounded(own, norm),
                  omit=bounded(raw - own, norm), external=bounded(external, norm),
                  restored=bounded(external, norm * ratio))
    for k, y in shifts.items():
        if k != 'full':
            y[~train] = 0.
    return shifts, metrics, float(error)
