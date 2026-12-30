"""Estimate task-balanced nonnegative residuals of fixed offline scores."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from l1_encode import check
from l123_bias import balance

ARMS = dict(learned=[0, 1, 2], no_dense=[0, 2], no_qwen=[0, 1],
            no_sparse=[1, 2], ordinary_only=[0, 1, 2])


def examples(db, values, held, ordinary_only):
    rows, weights = [], []
    for key in (('ordinary',) if ordinary_only else ('ordinary', 'dual')):
        ix = db[key]
        ix = ix[~held[ix[:, 0]]]
        check(not held[ix].any() and len(ix) > 0, 'Leak')
        a, b = ix[:, ::2].ravel(), ix[:, 1::2].ravel()
        rows.append(values[a] - values[b])
        weights.append(balance(db['group'][a]))
    return np.vstack(rows), np.concatenate(weights) / len(weights)


def solve(x, wt, cols):
    z = x[:, cols]
    rms = np.sqrt(wt @ np.square(z))
    check(np.isfinite(rms).all() and rms.min() > 0., 'Missing score variance')
    z = z / rms

    def criterion(b):
        v = z @ b
        cost = wt @ np.logaddexp(0., -v) + .001 * (b @ b)
        grad = -(wt * expit(-v)) @ z + .002 * b
        return cost, grad

    fit = minimize(criterion, np.zeros(len(cols)), jac=True, method='L-BFGS-B',
                   bounds=[(0., None)] * len(cols), options=dict(ftol=1.e-12, gtol=1.e-8))
    check(fit.success, str(fit.message))
    out = np.zeros(x.shape[1])
    out[cols] = fit.x / rms
    return out, dict(rms=rms.tolist(), standardized=fit.x.tolist(), loss=float(fit.fun))
