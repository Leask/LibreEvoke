"""Fold-only, role-specific log-length calibration."""

import numpy as np
from scipy.optimize import minimize

from l1_encode import check
from l1157_slotonly import ARMS as PREVIOUS

SEED = 116401
FIXED = dict(q_unit=(1., 0.), d_unit=(0., 1.), unit=(1., 1.))
NEW = (*FIXED, 'inverse', 'permuted', 'radial')
ARMS = (*PREVIOUS, *NEW)


def feature(x, train, rng):
    ids = np.unique(train)
    sq = x.astype(float)
    norm = np.sqrt(np.asarray(sq.multiply(sq).sum(axis=1)).ravel())
    nonempty = norm > 0.
    mu = float(np.log(norm[ids][nonempty[ids]]).mean())
    value = np.zeros_like(norm)
    value[nonempty] = mu - np.log(norm[nonempty])
    limit = np.log(2.)
    value = value.clip(-limit, limit)
    placebo = value.copy()
    placebo[ids] = rng.permutation(value[ids])
    check(np.isfinite(mu), 'Empty training support')
    return value, placebo, mu


def encode(x, value, power):
    if not power:
        return x, 0
    y = x.copy()
    bounds = np.finfo(np.float16)
    n = 0
    for start in range(0, x.shape[0], 1024):
        stop = min(start + 1024, x.shape[0])
        sl = slice(x.indptr[start], x.indptr[stop])
        scale = np.repeat(np.exp(power * value[start:stop]), np.diff(x.indptr[start:stop + 1]))
        raw = x.data[sl].astype(float) * scale
        clipped = np.where(raw == 0., 0., np.clip(raw, bounds.smallest_subnormal, bounds.max))
        n += int((raw != clipped).sum())
        y.data[sl] = clipped.astype('e')
    check(np.array_equal(y.data > 0., x.data > 0.), 'Positive support')
    check(np.isfinite(y.data).all() and np.array_equal(y.data, y.data.astype('e')), 'Storage')
    return y, n


def objective(scores, terms, scale):
    grad = np.zeros(len(scores))
    loss = 0.
    for i, j, wt in terms:
        w = wt.mean(1) / len(terms)
        z = (scores[j] - scores[i]) / scale
        maximum = np.maximum(0., z.max(1))
        v = np.exp(z - maximum[:, None])
        den = np.exp(-maximum) + v.sum(1)
        loss += (maximum + np.log(den)) @ w
        d = (v * (w / (scale * den))[:, None]).ravel()
        grad += np.bincount(j.ravel(), d, minlength=len(scores))
        grad -= np.bincount(i.ravel(), d, minlength=len(scores))
    return float(loss), grad


def fit(semantic, lexical, x, terms, scale):
    def value(beta):
        s = semantic * np.exp(x @ beta)
        loss, grad = objective(lexical + s, terms, scale)
        return loss, x.T @ (grad * s)

    result = minimize(value, np.zeros(2), jac=True, method='L-BFGS-B', bounds=[(-1., 1.)] * 2,
                      options=dict(maxiter=40, gtol=1.e-8, ftol=1.e-12))
    check(result.success and np.isfinite(result.x).all(), str(result.message))
    return result.x, dict(loss=float(result.fun), steps=int(result.nit))


def screen(table):
    a = table['dual']['arms']
    gate = {k: bool(np.all(np.array(a['radial']) > np.array(a[k]) + 1.e-12))
            for k in a if k != 'radial'}
    for task in ('agree', 'ordinary'):
        w = table[task]['arms']
        gate[task] = all(bool((np.asarray(w['radial'][0]) + 1.e-12 >= w[k][0]).all())
                         for k in ('lexical', 'live', 'soft'))
    return gate
