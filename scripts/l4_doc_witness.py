"""L4.15b. Construct a single quantized document index for all fit requests."""

import json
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
from l4_run import ROOT, check, save, verify
from l4_score import array_digest
from l4_witness import PAD, TEACHER, admit, guards

QUERY = '83c23bf92994644a4616a5be490e694839ca819ed86f895582d52ec9929dc157'


def bounds(rows, f):
    limit = np.full_like(f, np.inf)
    owner = {}
    for i, row in enumerate(rows):
        if i % 3 == 2:
            continue
        pos, neg = row['positive'], row['negative']
        limit[i, neg] = 0.
        for p, j in guards(f[i], pos, neg):
            gap = f[i, p] - f[i, j]
            limit[i, j] = min(limit[i, j], gap - min(gap / 2, 1e-4))
        for p in pos:
            check(p not in owner, 'Repeated positive across requests')
            owner[p] = i
    return limit, owner


def use_units(a, cap, limit, i, required):
    """Retain the minimum spill code. Empty slots cannot change feasibility."""
    active = (a[i] > 0) & (cap > 0)
    empty = np.zeros_like(cap)
    if not active.any() or a[i] @ cap < required:
        return empty
    upper = cap[active]
    matrix = a[:, active]
    check(np.isinf(limit[i]) and required > 0 and (limit >= 0).all(), 'Limits')
    restricted = (matrix @ upper) > limit
    constraints = [LinearConstraint(matrix[i], required, np.inf)]
    if restricted.any():
        constraints.append(LinearConstraint(matrix[restricted], -np.inf, limit[restricted]))
    res = milp(matrix.sum(0) + 1e-7, integrality=np.ones(len(upper)),
               bounds=Bounds(0., upper), constraints=constraints,
               options={'mip_rel_gap': 0., 'time_limit': 2.})
    if res.status == 2:
        return empty
    check(res.success, 'Integer optimization incomplete')
    empty[active] = np.rint(res.x).astype(cap.dtype)
    change = a @ empty
    check(change[i] >= required - 1e-6 and (change <= limit + 1e-6).all()
          and (empty <= cap).all() and (empty >= 0).all(), 'Invalid document witness')
    return empty


def common(a, cap, limit, i, required):
    levels = np.arange(128, dtype=float)
    candidates = np.rint(levels[:, None] * cap / 127.).astype(cap.dtype)
    gain = candidates @ a[i]
    ids = np.flatnonzero(gain >= required)
    if len(ids):
        # All effects are nonnegative; later steps cannot undo a violation.
        code = candidates[ids[0]]
        if (a @ code <= limit).all():
            return code
    return np.zeros_like(cap)


def construct(rows, base, unit, x, y, u, c, teacher):
    f = base / unit
    limit, owner = bounds(rows, f)
    query = split(x, u).tocsc()
    codes = {k: np.zeros_like(c) for k in 'ESW'}
    claims = {k: np.zeros(base.shape, bool) for k in codes}
    wrong = independent = compatible = accepted = 0
    for p, i in owner.items():
        neg = rows[i]['negative']
        gap = f[i, neg].max() - f[i, p]
        if gap < 0:
            continue
        wrong += 1
        target = gap + PAD
        mate = i + 1 - 2 * (i % 3)
        z = teacher[i] - teacher[mate]
        check(np.isfinite(z[[p] + neg]).all(), 'Missing contrast')
        agreed = z[p] > z[neg].max()
        accepted += int(agreed)
        keys = y['keys'][p].astype(np.int64) + WIDTH * (c[p] < 0)
        a = query[:, keys].toarray() / 127.
        cap = np.abs(c[p])
        independent += int(a[i] @ cap >= target)
        compatible += int(a[i] @ (cap * (a[mate] == 0)) >= target)
        code = use_units(a, cap, limit[:, p], i, target)
        if code.any():
            codes['W'][p] = code * np.sign(c[p])
            claims['W'][i, p] = True
            if agreed:
                codes['E'][p] = codes['W'][p]
                claims['E'][i, p] = True
        if agreed:
            other = common(a, cap, limit[:, p], i, target)
            if other.any():
                check(code.any(), 'Scalar solution missing from feasible set')
                codes['S'][p] = other * np.sign(c[p])
                claims['S'][i, p] = True
    check(len(owner) == 381 and wrong == 293, 'Fit cases')
    records, artifacts = {}, {}
    for key, quantized in codes.items():
        mask = claims[key]
        increment, visits, size = read(x, y, u, quantized, unit)
        check((increment / unit <= limit + 1e-6).all(), 'Retention violation')
        s = base + increment
        check((measure(s, rows)[:, :2] >= measure(base, rows)[:, :2] - 1e-12).all(),
              'Ranking or recall lost')
        for i, row in enumerate(rows):
            if i % 3 == 2:
                check(not increment[i].any(), 'Neutral query')
                continue
            pos, neg = row['positive'], row['negative']
            check(not increment[i, neg].any(), 'Judged opponent changed')
            for p, j in guards(base[i], pos, neg):
                check(s[i, p] > s[i, j] or
                      (base[i, p] == base[i, j] and s[i, p] == s[i, j] and p < j),
                      'Ranking guard')
            if mask[i].any():
                check(s[i, mask[i]].min() - s[i, neg].max() >= unit * (PAD - 1e-5),
                      'Repair not realized')
        records[key] = dict(levels=[wrong, independent, compatible], accepted=accepted,
                            repaired=int(mask.sum()), families=int(mask.reshape(47, -1).any(1).sum()),
                            postings=size, visited=int(visits.sum()),
                            metrics=measures(s, rows).mean(0).tolist())
        artifacts[key], artifacts[key + '_repairs'] = quantized, mask
    return records, artifacts


def main(out):
    enable()
    old = verify(ROOT / 'runs/j29', QUERY)
    prior = json.loads((old / 'summary.json').read_text())
    docs, rows, q, d = panel(False)
    base = frozen(docs, rows, q, d)[0]['F']
    check(prior['base'] == array_digest(base) and not any(r['dev'] for r in rows),
          'Fit only')
    teacher = teaching('j22', TEACHER, base)
    src, records = fit_heads()
    idf, unit = calibration('j18', ROUTE)
    x, y, sign, _, _ = routes(q, d, rows, idf)
    data = q, d, x, y, sign, mean_context(q)
    results = {}
    for seed in SEEDS:
        _, _, u, c = backbone(src, records, seed, data, False, True)
        stats, artifacts = construct(rows, base, unit, x, y, u, c, teacher)
        check(stats['E']['levels'][1] == prior['results'][str(seed)]['E']['levels'][1],
              'Different contribution budget')
        np.savez(out / f'{seed}.npz', **artifacts)
        results[str(seed)] = stats
        print(seed, stats['E']['levels'], [stats[k]['repaired'] for k in 'ESW'])
    better = all(t['E']['repaired'] > prior['results'][s]['E']['repaired']
                 for s, t in results.items())
    save(out / 'summary.json', dict(results=results, teacher=TEACHER, query=QUERY, origin=HEADS,
                                    base=array_digest(base), unit=unit, baseline=prior['baseline'],
                                    admitted=better and admit(results, prior['baseline'][0])))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
