"""Matched agreement and reversal supervision without a peer at serving."""

from collections import defaultdict

import numpy as np
from scipy.optimize import LinearConstraint, minimize
from scipy.special import expit

from l1_encode import check
from l123_bias import balance

ARMS = ('learned', 'independent', 'rotate', 'reverse', 'agree')


def align(db, keys, family):
    q, d = keys.T
    dual, ordinary = db['dual'], db['ordinary']
    check(np.array_equal(d, db['ids']), 'Catalog order')
    check((q[ordinary[:, 0]] == q[ordinary[:, 1]]).all(), 'Split query')
    check((q[dual[:, ::2]] == q[dual[:, 1::2]]).all(), 'Bad intent')
    check((d[dual] == d[dual[:, ::-1]]).all(), 'Bad reversal')
    pair = q[dual[:, ::2]]
    check((pair[:, 0] < pair[:, 1]).all(), 'Non-canonical query order')
    dyads, inverse = np.unique(pair, axis=0, return_inverse=True)
    lookup = defaultdict(dict)
    for a, b in ordinary:
        if family[d[a]] != family[d[b]]:
            table = lookup[q[a]]
            key = (d[a], d[b])
            check(key not in table and key[::-1] not in table, 'Duplicate')
            table[key] = (a, b)
    rows, pairs = [], []
    for t, (i, j) in enumerate(dyads):
        left, right = lookup[i], lookup[j]
        for key in sorted(left.keys() & right.keys()):
            rows.append((*left[key], *right[key]))
            pairs.append(t)
    same = np.array(rows, dtype=int).reshape(-1, 4)
    pairs = np.asarray(pairs, dtype=int)
    check(len(pairs) and np.array_equal(q[same[:, ::2]], dyads[pairs]), 'Agreement order')
    check((d[same[:, :2]] == d[same[:, 2:]]).all(), 'Agreement products')
    cross = family[d[dual[:, 0]]] != family[d[dual[:, 1]]]
    rev = np.isin(inverse, pairs) & cross
    matched = np.isin(pairs, inverse[rev])
    out = dict(reverse=(dual[rev], inverse[rev]), agree=(same[matched], pairs[matched]))
    for ix, labels in out.values():
        check(len(ix) > 0, 'No matches')
        check(len(np.unique(np.c_[labels, np.sort(d[ix[:, :2]], 1)], axis=0)) == len(ix),
              'Duplicate comparison')
        for k in ('group', 'block'):
            check((db[k][ix] == db[k][ix[:, :1]]).all(), 'Crossed ' + k)
    return out


def rotate(ix, ids):
    shuffled = ix.copy()
    order = np.argsort(ids, kind='stable')
    for group in np.split(order, np.flatnonzero(np.diff(ids[order])) + 1):
        shuffled[group, 2:] = ix[np.roll(group, 1), 2:]
    return shuffled


def coupled(v, independent):
    if independent:
        return (np.logaddexp(0., -v).sum(1) * (2. / 3.),
                -expit(-v) * (2. / 3.))
    loss = np.logaddexp(0., np.logaddexp(-v[:, 0], -v[:, 1]))
    return loss, -np.exp(-v - loss[:, None])


def build(z, db, matched, held):
    ix = db['ordinary']
    i, j = ix[~held[ix[:, 0]]].T
    check(len(i) and not held[j].any(), 'Ordinary leak')
    x = z[i] - z[j]
    wt = balance(db['group'][i])
    rms = np.sqrt(wt @ np.square(x.sum(1)))
    check(np.isfinite(rms) and rms > 0., 'Scale')
    tasks, counts = {}, {}
    for task, (a, ids) in matched.items():
        use = ~held[a[:, 0]]
        ix, labels = a[use], ids[use]
        check(len(ix) and not held[ix].any(), 'Paired leak')
        other = rotate(ix, labels)
        counts[task] = [len(ix), len(np.unique(labels)), int((other[:, 2:] != ix[:, 2:]).any(1).sum())]
        for key, rows in [(task, ix), (task + '_rot', other)]:
            tasks[key] = ((z[rows[:, ::2]] - z[rows[:, 1::2]]) / rms, balance(labels))
    return x / rms, wt, tasks, counts


def objective(w, x, wt, tasks, arm):
    selected = (arm,) if arm in ('agree', 'reverse') else ('agree', 'reverse')
    v = x @ w
    loss = .5 * (wt @ np.logaddexp(0., -v))
    grad = -.5 * ((wt * expit(-v)) @ x)
    for k in selected:
        a, u = tasks[k + ('_rot' if arm == 'rotate' else '')]
        costs, slope = coupled(a @ w, arm == 'independent')
        loss += .5 / len(selected) * (u @ costs)
        grad += .5 / len(selected) * np.einsum('i,ij,ijk->k', u, slope, a)
    change = w[1:] - w[0]
    regularizer = .002 * change / len(change)
    return (loss + .001 * np.square(change).mean(),
            grad + np.r_[-regularizer.sum(), regularizer])


def optimize(x, wt, tasks, arm):
    check(arm in ARMS, 'Unknown arm')
    n = x.shape[1] - 1
    bound = np.vstack([np.column_stack([np.full(n, -a), np.eye(n)]) for a in (.25, 4.)])
    constraint = LinearConstraint(bound, np.repeat([0., -np.inf], n), np.repeat([np.inf, 0.], n))
    start = np.ones(n + 1)
    args = (x, wt, tasks, arm)
    prior = objective(start, *args)[0]
    fit = minimize(objective, start, args=args, jac=True, method='SLSQP', constraints=[constraint],
                   bounds=[(.02, 4.)] + [(None, None)] * n, options=dict(ftol=1.e-10, maxiter=250))
    check(fit.success and fit.fun <= prior + 1.e-9, str(fit.message))
    ratio = fit.x[1:] / fit.x[0]
    check(ratio.min() >= .25 - 1.e-6 and ratio.max() <= 4. + 1.e-6, 'Infeasible fit')
    return ratio.clip(.25, 4.), [float(prior), float(fit.fun)]
