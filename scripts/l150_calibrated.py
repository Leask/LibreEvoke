"""Separate logistic calibration and relative lexical role weights."""

import numpy as np
from scipy.optimize import LinearConstraint, minimize
from scipy.special import expit

from l1_encode import check
from l123_bias import balance
from l149_role import WIDTH

ARMS = ('learned', 'scalar', 'shuffled', 'joint', 'digits', 'generic')


def mapping(mode):
    check(mode in ARMS, 'Invalid fit')
    ids = np.arange(WIDTH)
    if mode == 'scalar':
        ids[:] = 0
    elif mode == 'digits':
        ids = (ids == 3).astype(int)
    elif mode == 'generic':
        ids[3] = 5
    return np.unique(ids, return_inverse=True)[1]


def optimize(z, wt):
    check(np.isclose(wt.sum(), 1.) and (wt > 0.).all(), 'Sample weights')
    rms = np.sqrt(wt @ np.square(z.sum(1)))
    check(np.isfinite(rms) and rms > 0., 'Singular scale')
    z = z / rms
    n = z.shape[1] - 1
    eye = np.eye(n)
    bound = np.vstack([np.column_stack([np.full(n, -a), eye]) for a in (.25, 4.)])
    constraint = LinearConstraint(bound, np.repeat([0., -np.inf], n),
                                  np.repeat([np.inf, 0.], n))

    def cost(w):
        v = z @ w
        diff = w[1:] - w[0]
        loss = wt @ np.logaddexp(0., -v) + .001 * np.square(diff).mean()
        reg = .002 * diff / n
        grad = -(wt * expit(-v)) @ z + np.r_[-reg.sum(), reg]
        return loss, grad

    start = np.ones(n + 1)
    fit = minimize(cost, start, jac=True, method='SLSQP', constraints=[constraint],
                   bounds=[(.02, 4.)] + [(None, None)] * n, options=dict(ftol=1.e-10, maxiter=250))
    check(fit.success and fit.fun <= cost(start)[0] + 1.e-9, str(fit.message))
    ratio = fit.x[1:] / fit.x[0]
    check(ratio.min() >= .25 - 1.e-6 and ratio.max() <= 4. + 1.e-6, 'Infeasible fit')
    return ratio.clip(.25, 4.), dict(scale=float(rms), gain=float(fit.x[0]),
                                   loss=[float(cost(start)[0]), float(fit.fun)])


def train(sem, x, db, train_mask, mode):
    design, weights = [], []
    index = mapping(mode)
    pairs = np.eye(index.max() + 1)[index]
    features = np.column_stack([sem, x @ pairs])
    for name in (('ordinary', 'dual') if mode == 'joint' else ('ordinary',)):
        ix = db[name]
        ix = ix[train_mask[ix[:, 0]]]
        check(train_mask[ix].all() and len(ix), 'Split comparison')
        a, b = ix[:, ::2].ravel(), ix[:, 1::2].ravel()
        design.append(features[a] - features[b])
        weights.append(balance(db['group'][a]))
    w, metrics = optimize(np.vstack(design), np.concatenate(weights) / len(weights))
    return w[index], metrics
