"""Minimal same-support transport for *simultaneous* TRAIN pair repairs."""

from itertools import combinations
import json
import os
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog

from l3_train_audit import folder, require


FLOOR = 1e-4
TARGET = 1e-4
TOL = 1e-8


def minimum(c, a, b, eq):
    """All variables >= 0. Check both feasibility systems and duality gap."""
    # HiGHS shares its scheduler. Only pin the dedicated single-core worker.
    options = dict(primal_feasibility_tolerance=1e-9, dual_feasibility_tolerance=1e-9)
    if hasattr(os, 'sched_getaffinity') and len(os.sched_getaffinity(0)) == 1:
        options['threads'] = 1
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='Unrecognized options.*threads',
                                category=OptimizeWarning)
        sol = linprog(c, A_ub=a, b_ub=b, A_eq=eq[None], b_eq=[1. - FLOOR],
                      method='highs-ds', options=options)
    if sol.status == 2:
        return None
    require(sol.success and np.isfinite(sol.x).all())
    x = sol.x
    y, z = sol.ineqlin.marginals, sol.eqlin.marginals[0]
    require(x.min() >= -TOL and np.max(a @ x - b) <= TOL
            and abs(eq @ x - (1. - FLOOR)) <= TOL)
    require(y.max() <= TOL and (c - a.T @ y - eq * z).min() >= -TOL
            and abs(c @ x - (b @ y + (1. - FLOOR) * z)) <= TOL)
    return x


def cost(p, diff, threshold):
    """diff @ new >= threshold. The positive increments sum to TV."""
    k = len(p)
    eye = np.eye(k)
    floor = p * FLOOR
    rhs = diff @ floor - threshold
    a = np.block([[-diff, np.zeros_like(diff)], [eye, -eye]])
    c = np.r_[np.zeros(k), np.ones(k)]
    solution = minimum(c, a, np.r_[rhs, p - floor], 1. - c)
    if solution is None:
        # Relax all margins equally, not the simplex. Positive minimum
        # slack, independently dual-checked, is necessary to reject.
        relaxed = np.column_stack((-diff, -np.ones(len(diff))))
        slack = minimum(np.r_[np.zeros(k), 1.], relaxed, rhs, np.r_[np.ones(k), 0.])
        require(slack is not None and slack[-1] > 10 * TOL)
        return np.inf
    new = solution[:k] + floor
    tv = .5 * abs(new - p).sum()
    require(abs(tv - c @ solution) < TOL and abs(new.sum() - 1.) < TOL
            and np.min(diff @ new - threshold) >= -TOL
            and (new > 0).all() and (new >= floor - TOL).all())
    return float(tv)


def curve(p, diff, bias, fine=4):
    """Entry j is minimum TV among all simultaneous subsets of size j."""
    require(diff.shape == (len(bias), len(p)) and 0 < fine <= len(bias)
            and np.isfinite(diff).all() and np.isfinite(bias).all()
            and p.min() > 0 and abs(p.sum() - 1.) <= 1e-12)
    old = diff @ p + bias
    keep = old >= 0
    bad = np.flatnonzero(~keep[:fine])
    costs = [0.]
    for n in range(1, len(bad) + 1):
        best = np.inf
        for chosen in combinations(bad, n):
            select = keep.copy()
            select[list(chosen)] = True
            required = np.where(keep, np.minimum(TARGET, old), TARGET)
            best = min(best, cost(p, diff[select], (required - bias)[select]))
        require(best + TOL >= costs[-1])
        costs.append(best)
    return np.asarray(costs)


def distribution(values):
    return dict(zip(('min', 'q25', 'median', 'q75', 'p95', 'max'),
                    map(float, np.quantile(values, [0., .25, .5, .75, .95, 1.])), strict=True))


def study(base):
    train, _ = folder(base, 'ta3103')
    feat, _ = folder(base, 'tb3101')
    fit, meta = folder(base, 'tc3101')
    mats = [np.load(fit / f'{seed}-1-both.npy', allow_pickle=False)
            for seed in (31011, 31013, 31019)]
    truth = json.loads((train / 'both.json').read_bytes())[:256]
    alpha, temp = meta['scale']['alpha'], meta['scale']['temperature']
    records = []
    for path in ('block-0-32.npz', 'block-32-256.npz'):
        with np.load(feat / path, allow_pickle=False) as loaded:
            show = {k: loaded[k] for k in loaded.files}
        for i, weights in enumerate(show['qw']):
            n = len(records)
            s, t = truth[n]
            labels = np.array([s, -s, t, -t])
            pairs = [(a, b) for a in range(4) for b in range(4) if labels[a] > labels[b]]
            pairs += [(a, 4) for a in range(4)]
            require(len(pairs) == 8)
            w = weights.astype(float)
            p = w / w.sum()
            h, e = show['vectors'][i].astype(float)
            spent = []
            for z in mats:
                a = ((h @ z.T) * e).sum(axis=1)
                spent.append(.5 * (p * abs(a - p @ a)).sum())
            key = show['qk'][i]
            docs = np.zeros((5, len(w)))
            for j, ids in enumerate(show['dk'][i]):
                lookup = dict(zip(ids, show['dw'][i, j], strict=True))
                docs[j] = [lookup.get(k, 0.) for k in key]
            lex = show['lex'][i]
            diff = np.stack([docs[a] - docs[b] for a, b in pairs]) * (w.sum() / temp)
            bias = np.array([lex[a] - lex[b] for a, b in pairs]) * (alpha / temp)
            values = curve(p, diff, bias)
            budget = float(np.mean(spent))
            require(not np.any(abs(values[1:] - budget) < 10 * TOL))
            records.append((len(values) - 1, budget, int((values <= budget).sum()) - 1,
                            int(np.isfinite(values).sum()) - 1, values[-1]))
    require(len(records) == 256 and sum(r[0] for r in records) == 367)
    errors = [r for r in records if r[0]]
    solved = [r for r in errors if np.isfinite(r[4])]
    return dict(topics=len(errors), pairs=sum(r[0] for r in errors),
                subsets=sum(2 ** r[0] - 1 for r in errors),
                spent=distribution([r[1] for r in errors]),
                complete=distribution([r[4] for r in solved]),
                same=dict(pairs=sum(r[2] for r in errors),
                          any=sum(r[2] > 0 for r in errors),
                          all=sum(r[2] == r[0] for r in errors)),
                unlimited=dict(pairs=sum(r[3] for r in errors),
                               any=sum(r[3] > 0 for r in errors), all=len(solved)))
