"""Constrained quadratic projection of one or both crossed preference axes."""

import numpy as np
from scipy.optimize import minimize

from l1_encode import check
from l123_bias import balance
from l156_response import bucket, stats

WIDTH = 36
ARMS = ('learned', 'contrast', 'both', 'zero', 'random', 'scalar')


def roles(doc, loc, train):
    check(loc.shape == doc.data.shape, 'Locator')
    df, mean = stats(doc, train)
    band = np.searchsorted([.02, .20], df, side='right')
    out = np.empty(doc.nnz, np.uint8)
    for start in range(0, doc.nnz, 250000):
        sl = slice(start, start + 250000)
        i = doc.indices[sl]
        level = bucket(doc.data[sl], mean[i])
        out[sl] = 12 * band[i] + 4 * level + np.minimum(3, loc[sl])
    check(out.max() < WIDTH, 'Invalid roles')
    return out


def design(hit, doc, keys, code):
    row, col, left, right = hit
    index = doc.copy()
    index.data = np.arange(1, doc.nnz + 1, dtype=np.int32)
    pos = np.asarray(index[keys[row, 1], col]).ravel() - 1
    check((pos >= 0).all() and np.array_equal(doc.data[pos], right), 'Match alignment')
    z = row * WIDTH + code[pos]
    x = np.bincount(z, left.astype(float) * right, minlength=len(keys) * WIDTH)
    return x.reshape(len(keys), WIDTH), pos


def axes(scores, ix):
    a = scores[ix[:, 0]] - scores[ix[:, 1]]
    b = scores[ix[:, 2]] - scores[ix[:, 3]]
    return .5 * (a - b), .5 * (a + b)


def rms(values, mass):
    v = np.sqrt(mass @ np.square(values))
    check(np.isfinite(v) and v > 0., 'Unscaled margin')
    return float(v)


def solve(gram, rhs, scalar):
    n = len(rhs)
    if scalar:
        gram = np.array([[gram.sum()]])
        rhs = np.array([rhs.sum()])

    def loss(w):
        g = gram @ w - rhs
        return float(w @ (g - rhs)), 2. * g

    fit = minimize(loss, np.zeros(len(rhs)), jac=True, method='L-BFGS-B',
                   bounds=[(-.5, .5)] * len(rhs), options=dict(ftol=1.e-12, gtol=1.e-9))
    check(fit.success and fit.fun <= 1.e-10, str(fit.message))
    return np.broadcast_to(fit.x, (n,)).copy()


def train(x, base, teacher, db, held, seed):
    def train_rows(task):
        ix = db[task]
        select = ix[~held[ix[:, 0]]]
        check(len(select) and not held[select].any(), 'Family leak')
        return select, balance(db['group'][select[:, 0]])

    ix, wt = train_rows('dual')
    match, mass = train_rows('ordinary')
    b, c = axes(base, ix)
    tb, tc = axes(teacher, ix)
    xb, xc = axes(x, ix)
    sigma = rms(c, wt) / rms(tc, wt)
    tb, tc = sigma * tb, sigma * tc
    vb, vc = rms(b, wt) ** 2, rms(c, wt) ** 2
    a, f = match.T
    ordinary = rms(base[a] - base[f], mass) ** 2
    gram = .05 * np.eye(x.shape[1]) / x.shape[1]
    gram += xb.T @ ((wt / vb)[:, None] * xb) + xc.T @ ((wt / vc)[:, None] * xc)
    for start in range(0, len(a), 8192):
        sl = slice(start, start + 8192)
        v = x[a[sl]] - x[f[sl]]
        gram += v.T @ ((mass[sl] / ordinary)[:, None] * v)
    noise = np.random.default_rng(seed).choice([-1., 1.], len(b))
    delta = xb.T @ ((tb - b) * wt / vb)
    other = xc.T @ ((tc - c) * wt / vc)
    rhs = dict(learned=delta, contrast=other, both=delta + other, zero=xb.T @ (-b * wt / vb),
               random=xb.T @ ((noise * tb - b) * wt / vb), scalar=delta)
    return {k: solve(gram, rhs[k], k == 'scalar') for k in ARMS}, sigma


def errors(base, scores, target, ix, group):
    before = axes(base, ix)
    after = axes(scores, ix)
    teacher = axes(target, ix)
    wt = balance(group[ix[:, 0]])
    return [float(wt @ np.square(y - t) / (wt @ np.square(x - t)))
            for x, y, t in zip(before, after, teacher, strict=True)]
