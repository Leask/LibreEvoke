"""Learn lexical repetition versus presence without adding a posting."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from l1_encode import check
from l123_bias import balance

TEMP = .02
REG = .001


def channels(document, rng):
    check(document.has_canonical_format and (document.data > 0.).all(),
          'Noncanonical lexical postings')
    binary = document.copy()
    binary.data.fill(1.)
    shuffled = document.copy()
    for lo, hi in zip(document.indptr, document.indptr[1:]):
        rng.shuffle(shuffled.data[lo:hi])
    return binary, shuffled


def dataset(m, group, use):
    check(use.dtype == bool and use.any(), 'Empty training subset')
    select = np.flatnonzero(use)
    return m[select], balance(group[select])


def objective(w, panels):
    loss = REG * (w.sum() - 1.) ** 2
    grad = np.full(len(w), 2. * REG * (w.sum() - 1.))
    for (m, weights), factor in zip(panels, (.75, .25), strict=True):
        logits = -(m[:, :, 0] + m[:, :, 1:] @ w) / TEMP
        norm = np.logaddexp(0., logsumexp(logits, axis=1))
        loss += factor * (weights @ norm)
        prob = np.exp(logits - norm[:, None])
        grad -= factor / TEMP * np.einsum('i,ij,ijk->k', weights, prob, m[:, :, 1:])
    return float(loss), grad


def fit(panels):
    n = panels[0][0].shape[2] - 1
    init = np.full(n, 1. / n)
    result = minimize(objective, init, args=(panels,), method='SLSQP', jac=True,
                      bounds=[(0., 4.)] * n,
                      constraints=[dict(type='ineq', fun=lambda w: 4. - w.sum())],
                      options=dict(ftol=1.e-10, maxiter=80))
    w = result.x
    check(result.success and np.isfinite(w).all() and (w >= 0.).all()
          and w.sum() <= 4.000001, 'Invalid lexical fit: ' + result.message)
    return w
