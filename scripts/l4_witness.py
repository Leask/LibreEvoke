"""L4.15. Fit-only certificates on shared gates, not document-wise oracles."""

from pathlib import Path
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from l4_abstain import backbone, read, split, teaching
from l4_axis import WIDTH, calibration, panel, routes
from l4_axis_fit import SEEDS, mean_context
from l4_decide import HEADS, ROUTE, fit_heads
from l4_kp_eval import frozen, measure
from l4_ps_eval import measures
from l4_response_fit import enable
from l4_run import check, save
from l4_score import array_digest

TEACHER = '796f0aa579ca45998afc9ceecdfac6bffbdc11be25bc56ae5c2620a379a6ec71'
PAD = .05


def contributions(x, y, u, c):
    """An independent query gate per key, shared by all documents."""
    index = split(y, c).tocsc()
    keys = x['keys'].astype(np.int64) + WIDTH * (u < 0)
    raw = index[:, keys.ravel()].T.toarray().reshape(*keys.shape, len(c))
    return (raw * np.abs(u[:, :, None]) / 127.).transpose(0, 2, 1)


def guards(f, pos, neg):
    order = np.argsort(-f, kind='stable')
    rival = np.ones(len(f), bool)
    rival[pos] = False
    result = set()
    for p in pos:
        result.update((p, n) for n in neg if f[p] > f[n])
        rank = np.flatnonzero(order == p)[0]
        if rank < 100:
            result.update((p, int(j)) for j in order[rank + 1:] if rival[j])
    return sorted(result)


def feasible(f, a, neg, eligible, protect):
    """Lexicographic maximum #repaired then minimum total score and gate use."""
    width = a.shape[1]
    if not eligible:
        return np.zeros(width), []
    m = len(eligible)
    constraints = []
    if protect:
        p, j = np.asarray(protect).T
        gap = f[p] - f[j]
        coef = a[j] - a[p]
        room = gap - np.minimum(gap / 2, 1e-4)
        # Rows already implied by the box need not go to the solver.
        active = coef.clip(min=0).sum(1) > room
        if active.any():
            mat = np.pad(coef[active], ((0, 0), (0, m)))
            constraints.append(LinearConstraint(mat, -np.inf, room[active]))
    p = np.repeat(eligible, len(neg))
    n = np.tile(neg, m)
    coef = a[n] - a[p]
    deficit = f[n] - f[p] + PAD
    big = np.maximum(0., deficit + coef.clip(min=0).sum(1))
    binary = np.repeat(np.eye(m), len(neg), axis=0) * big[:, None]
    constraints.append(LinearConstraint(np.column_stack((coef, binary)), -np.inf,
                                        big - deficit))
    integral = np.r_[np.zeros(width), np.ones(m)]

    def optimize(cost):
        result = milp(cost, integrality=integral, bounds=Bounds(0., 1.),
                      constraints=constraints, options={'mip_rel_gap': 0., 'time_limit': 2.})
        check(result.success and np.isfinite(result.x).all(), 'No optimal certificate')
        return result.x

    count = round(optimize(-integral)[width:].sum())
    if not count:
        return np.zeros(width), []
    constraints.append(LinearConstraint(integral, count, count))
    solution = optimize(np.r_[1. + a.sum(0), np.zeros(m)])
    chosen = [j for j, flag in zip(eligible, solution[width:], strict=True) if flag > .5]
    check(len(chosen) == count, 'Inconsistent cardinality')
    return solution[:width].clip(0., 1.), chosen


def proposals(row, f, a, z):
    pos, neg = row['positive'], row['negative']
    wrong = [p for p in pos if f[p] <= f[neg].max()]
    alone, separate, eligible = [], [], []
    if z is not None:
        check(np.isfinite(z[pos + neg]).all(), 'Missing teacher pair')
    for p in wrong:
        gap = f[neg] - f[p] + PAD
        if a[p].sum() >= gap.max():
            alone.append(p)
        if ((a[p] - a[neg]).clip(min=0).sum(1) >= gap).all():
            separate.append(p)
            if z is None or z[p] > z[neg].max():
                eligible.append(p)
    return wrong, alone, separate, eligible


def oracle(rows, base, unit, x, y, u, c, matrix, judge, scalar=False):
    targets = np.zeros_like(u)
    certified = np.zeros(base.shape, bool)
    levels = np.zeros(4, int)
    accepted = 0
    protected = []
    for i, row in enumerate(rows):
        if i % 3 == 2:
            continue
        pos, neg = row['positive'], row['negative']
        f, a = base[i] / unit, matrix[i]
        z = None if judge is None else judge[i] - judge[i + 1 - 2 * (i % 3)]
        cases = proposals(row, f, a, z)
        levels += np.array(list(map(len, cases)))
        accepted += sum(z is None or z[j] > z[neg].max() for j in cases[0])
        guard = guards(f, pos, neg)
        protected.extend((i, p, j) for p, j in guard)
        g, chosen = feasible(f, a.sum(1, keepdims=True) if scalar else a,
                             neg, cases[-1], guard)
        targets[i] = g
        certified[i, chosen] = True
    increment, _, _ = read(x, y, u * targets, c, unit)
    check(np.allclose(increment, (matrix @ targets[..., None])[..., 0] * unit,
                      rtol=2e-6, atol=1e-11), 'Compiled contribution drift')
    s = base + increment
    ii, p, j = np.asarray(protected).T
    check(((s[ii, p] > s[ii, j]) | ((s[ii, p] == s[ii, j]) & (p < j)
          & (base[ii, p] == base[ii, j]))).all(), 'Protected win lost')
    for i, p in zip(*np.nonzero(certified), strict=True):
        check(s[i, p] - s[i, rows[i]['negative']].max() >= (PAD - 1e-5) * unit,
              'Unsupported repair')
    check((measure(s, rows)[:, :2] >= measure(base, rows)[:, :2] - 1e-12).all(),
          'Damaged top ten or recall')
    stats = dict(levels=levels.tolist(), accepted=int(accepted), repaired=int(certified.sum()),
                 families=int(certified.reshape(len(rows) // 3, -1).any(1).sum()),
                 protected=len(protected), metrics=measures(s, rows).mean(0).tolist())
    return targets, certified, stats


def admit(results, baseline):
    return all(v['E']['levels'][0] == 293 and v['E']['repaired'] >= 30
               and v['E']['families'] >= 12 and v['E']['metrics'][0] > baseline
               and v['E']['repaired'] > v['S']['repaired'] for v in results.values())


def run(out):
    enable()
    docs, rows, q, d = panel(False)
    check(len(rows) == 141 and not any(r['dev'] for r in rows), 'Fit only')
    base = frozen(docs, rows, q, d)[0]['F']
    teacher = teaching('j22', TEACHER, base)
    check(teacher is not None, 'Teacher missing')
    src, records = fit_heads()
    idf, unit = calibration('j18', ROUTE)
    x, y, signs, _, _ = routes(q, d, rows, idf)
    data = q, d, x, y, signs, mean_context(q)
    baseline = measures(base, rows).mean(0).tolist()
    results = {}
    for seed in SEEDS:
        _, _, u, c = backbone(src, records, seed, data, False, True)
        matrix = contributions(x, y, u, c)
        check(np.allclose(matrix.sum(2) * unit, read(x, y, u, c, unit)[0],
                          rtol=1e-13, atol=1e-14), 'All-on mismatch')
        result, codes = {}, {}
        for key in ('E', 'S', 'W'):
            g, targets, stats = oracle(rows, base, unit, x, y, u, c, matrix,
                                       None if key == 'W' else teacher, key == 'S')
            result[key] = stats
            codes[key], codes[key + '_repairs'] = g, targets
            print(seed, key, stats['repaired'], stats['families'])
        result['changed_queries'] = int((codes['E'] != codes['W']).any(1).sum())
        np.savez(out / f'{seed}.npz', **codes)
        results[str(seed)] = result
    check(len(results) == 3, 'Seeds')
    save(out / 'summary.json', dict(results=results, admitted=admit(results, baseline[0]),
                                    teacher=TEACHER, origin=HEADS, unit=unit, baseline=baseline,
                                    base=array_digest(base)))


if __name__ == '__main__':
    run(Path(sys.argv[1]))
