"""Decompose co-occurrence error and crossed predictor sensitivity."""

import numpy as np
from scipy.special import expit

from l1_encode import check
from l189_exclusive import evaluate, weights


def predict(x, meta):
    if 'mean' in meta:
        return np.full(len(x), meta['mean'])
    v = np.asarray(meta['coef'])
    return expit(((x - meta['location']) / meta['scale']) @ v[:-1] + v[-1])


def factors(y, p, q):
    a, b, c = y.T
    check(np.all(c <= np.minimum(a, b)) and np.all(c + 1.e-10 >= a + b - 1.), 'Joint bounds')
    v = np.c_[(a - p) * q, (b - q) * p, (a - p) * (b - q), c - a * b]
    check(np.allclose(v.sum(1), c - p * q, atol=1.e-12), 'Error decomposition')
    return v


def cross(y, mass, groups, x, z):
    metrics = [evaluate(y, p * q, mass, groups)
               for p, q in [(x[0], z[0]), (x[1], z[0]), (x[0], z[1]), (x[1], z[1])]]
    result = {}
    for key in ('component', 'pooled'):
        r, u, v, s = (np.asarray(t[key][:2]) for t in metrics)
        a, b = .5 * (u - r + s - v), .5 * (v - r + s - u)
        check(np.allclose(a + b, s - r, atol=1.e-12), 'Order')
        result[key] = np.stack([a, b, s - r]).tolist()
    return result


def audit(y, mass, groups, side):
    p, q = (d['learned'] for d in side)
    v = factors(y, p, q)
    error = dict(pooled=(mass / mass.sum() @ v).tolist(),
                 component=(weights(groups, mass) @ v).tolist())
    table = {}
    for name in ('column', 'base'):
        x, z = [(d[name], d['learned']) for d in side]
        table[name] = cross(y[:, 2], mass, groups, x, z)
    conditioned = {}
    for i, name in enumerate(('query', 'document')):
        take = y[:, 1 - i] > 0.
        other = y[take, 1 - i]
        goal = y[take, 2] / other
        conditioned[name] = {arm: evaluate(goal, side[i][arm][take], mass[take] * other,
                                           groups[take])
                             for arm in ('learned', 'base', 'column')}
    return dict(error=error, attribution=table, given=conditioned, n=len(y),
                groups=len(np.unique(groups)), mass=float(mass.sum()))
