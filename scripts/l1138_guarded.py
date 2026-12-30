"""Train soft grids subject to two historical margin equalities."""

import numpy as np
from scipy.optimize import LinearConstraint, minimize
from scipy.special import expit

from l1_encode import check
from l123_bias import balance
from l1136_even import ARMS as PRIOR_ARMS
from l1137_contrast import basis

MODES = ('source_', 'even_', 'reverse_')
ARMS = PRIOR_ARMS + tuple('guard_' + p + k for p in MODES for k in 'ab')


def references(k):
    return ('lexical', 'hard_grid', 'hard', 'soft', 'recycle', 'null_' + k,
            'source_' + k, 'even_' + k, 'reverse_' + k, 'guard_even_' + k,
            'guard_reverse_' + k)


def protect(z, db, held, base):
    edges = db['ordinary']
    a, b = edges[~held[edges[:, 0]]].T
    check(len(a) and not held[b].any(), 'Mixed historical pair')
    mass = balance(db['group'][a])
    t = z[a] - z[b]
    q, _, _ = basis(t, mass)
    h = t @ q[:, :2]
    dual = h.T * mass
    c = dual @ t[:, 1:]
    _, s, v = np.linalg.svd(c, full_matrices=False)
    check(s[1] > s[0] * 1.e-10, 'Lost equality')
    eq = np.column_stack([-v @ base, v])
    return eq, (a, b, mass, t[:, 1:], dual)


def loss(w, x, wt):
    margin = x @ w
    diff = w[1:] - w[0]
    reg = .002 * diff / len(diff)
    value = wt @ np.logaddexp(0., -margin) + .5 * (reg @ diff)
    grad = x.T @ (-wt * expit(-margin)) + np.r_[-reg.sum(), reg]
    return 100. * value, 100. * grad


def fit(z, db, held, eq, base, saved):
    edges = db['ordinary']
    a, b = edges[~held[edges[:, 0]]].T
    check(len(a) and not held[b].any(), 'Mixed pair')
    mass = balance(db['group'][a])
    raw = z[a] - z[b]
    rms = np.sqrt(mass @ (raw.sum(1) ** 2))
    check(rms > 0., 'Scale')
    x = raw / rms
    check(abs(loss(np.ones(10), x, mass)[0] / 100. - saved[0]) < 1.e-10, 'Prior')
    matrix = np.column_stack([np.full(9, -1.), np.eye(9)])
    lo = matrix.copy()
    lo[:, 0] = -.5
    hi = matrix.copy()
    hi[:, 0] = -1.5
    region = [LinearConstraint(lo, 0., np.inf), LinearConstraint(hi, -np.inf, 0.)]

    def solve(start, constraints):
        r = minimize(loss, start, args=(x, mass), jac=True, method='SLSQP',
                     constraints=constraints, bounds=[(.02, 4.)] + [(None, None)] * 9,
                     options=dict(ftol=1.e-8, maxiter=1500))
        check(r.success, str(r.message))
        return r.x, float(r.fun / 100.)

    _, old = solve(np.ones(10), region)
    check(abs(old - saved[1]) < 1.e-7, 'Unguarded replay')
    start = np.r_[1., base]
    prior = float(loss(start, x, mass)[0] / 100.)
    w, final = solve(start, region + [LinearConstraint(eq, 0., 0.)])
    check(old <= final + 1.e-7 and final <= prior + 1.e-9, 'Constrained optimum')
    c = w[1:] / w[0]
    check(min(c) > .5 - 1.e-7 and max(c) < 1.5 + 1.e-7, 'Coefficient bounds')
    c = c.clip(.5, 1.5)
    check(np.max(abs(eq @ np.r_[1., c])) < 1.e-7, 'Constraint drift')
    return c, dict(prior=prior, final=final, replay=old, gain=float(w[0]),
                   active=int(np.sum(abs(c - 1.) >= .5 - 1.e-7)))


def motion(tools, shift, plain, actual):
    a, b, mass, grid, dual = tools
    raw = grid @ shift
    round_step = plain[a] - plain[b]
    final = actual[a] - actual[b]

    def report(v):
        rms = float(np.sqrt(mass @ np.square(v)))
        projection = float(np.linalg.norm(dual @ v))
        check(projection <= rms + 1.e-10, 'Projection')
        return dict(rms=rms, share=projection / rms if rms else 0., leak=projection)

    check(np.linalg.norm(dual @ raw) < 1.e-8, 'Aggregate drift')
    return dict(raw=report(raw), fp16=report(round_step), actual=report(final),
                rounding=report(round_step - raw))
