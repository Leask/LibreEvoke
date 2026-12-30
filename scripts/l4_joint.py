"""Fit-only integer intersections across requests for one physical posting list."""

from pathlib import Path
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from l4_abstain import backbone, read, split
from l4_axis import WIDTH, calibration, panel, support
from l4_axis_fit import SEEDS, mean_context
from l4_decide import ROUTE, fit_heads
from l4_doc_witness import bounds
from l4_kp_eval import frozen, measure
from l4_ps_eval import measures
from l4_repair import CERT, verified
from l4_response_fit import enable
from l4_run import check, save
from l4_score import array_digest
from l4_views import direction, rephrase
from l4_witness import PAD


def view(docs, d, rows, q, idf, path=None, variant='A'):
    if path:
        folder, info = verified(*path)
        check(info['view'] == variant, 'Wrong query frame')
        with np.load(folder / 'queries.npz', allow_pickle=False) as data:
            q = dict(data)
        rows = rephrase(rows, variant)
    base = frozen(docs, rows, q, d)[0]['F']
    if path:
        check(info['base'] == array_digest(base), 'View score drift')
    signs = np.array([direction(r['query']) for r in rows], np.float32)
    x, y = support(q, idf, 32), support(d, idf, 96)
    x['weights'][signs == 0] = 0
    return rows, base, (q, d, x, y, signs, mean_context(q))


def requirements(rows, f):
    limit, owner = bounds(rows, f)
    target = np.zeros_like(f)
    for p, i in owner.items():
        neg = rows[i]['negative']
        gap = f[i, neg].max() - f[i, p]
        if gap < 0:
            continue
        target[i, p] = gap + PAD
    return limit, target


def solve(a, cap, limit, target):
    """Nonnegative increments: columns not helping any deficit can be dropped."""
    need = target > 0
    code = np.zeros_like(cap)
    if not need.any():
        return code
    live = (cap > 0) & (a[need] > 0).any(0) & ~(a[limit == 0] > 0).any(0)
    if not live.any():
        return code
    m, upper = a[:, live], cap[live]
    reachable = m @ upper
    if (reachable[need] < target[need]).any():
        return code
    keep = need | (reachable > limit)
    result = milp(m.sum(0) + 1e-7, integrality=np.ones(len(upper)),
                  bounds=Bounds(0, upper),
                  constraints=LinearConstraint(m[keep], target[keep], limit[keep]),
                  options={'mip_rel_gap': 1e-4 if need.sum() > 1 else 0.,
                           'time_limit': 10.})
    if result.status == 2:
        return code
    check(result.success, f'Unresolved integer program: {result.message}')
    code[live] = np.rint(result.x).astype(code.dtype)
    score = a @ code
    check((score >= target - 1e-6).all() and (score <= limit + 1e-6).all()
          and (code >= 0).all() and (code <= cap).all(), 'Intersection invalid')
    return code


def matrix(x, y, u, c):
    keys = y['keys'].astype(np.int64) + WIDTH * (c < 0)
    q = split(x, u).tocsc()
    return q[:, keys.ravel()].T.toarray().reshape(*c.shape, len(u)).transpose(0, 2, 1) / 127.


def evaluate(rows, base, unit, x, y, u, code):
    delta, work, size = read(x, y, u, code, unit)
    check(not delta[2::3].any(), 'Neutral drift')
    s = base + delta
    changed = measure(s, rows)[:, :2] - measure(base, rows)[:, :2]
    repairs, damage = np.zeros((2, len(code)), bool)
    for i, row in enumerate(rows):
        if i % 3 == 2:
            continue
        pos, neg = row['positive'], row['negative']
        before = base[i, pos] - base[i, neg].max()
        after = s[i, pos] - s[i, neg].max()
        repairs[pos] = (before <= 0) & (after >= (PAD - 1e-5) * unit)
        damage[pos] = (before > 0) & (after <= 0)
    metrics = measures(s, rows)
    stats = dict(metrics=metrics.mean(0).tolist(), postings=size, visits=int(work.sum()),
                 repaired=int(repairs.sum()), broken=int(damage.sum()),
                 lost=(changed < -1e-12).sum(0).tolist())
    return stats, metrics, repairs, delta / unit


def intersect(matrices, problems, c):
    limits, gaps = [np.stack(group) for group in zip(*problems, strict=True)]
    wrong = gaps.max(1) > 0
    both = wrong.all(0)
    active = wrong.any(0)
    codes = {k: np.zeros_like(c) for k in ('A', 'B', 'J', 'D')}
    independent = np.zeros_like(wrong)
    possible = np.zeros(len(c), bool)
    shared = np.zeros(len(c), bool)
    for p in np.flatnonzero(active):
        cap = np.abs(c[p])
        a = np.vstack([m[p] for m in matrices])
        b, t = limits[:, :, p].ravel(), gaps[:, :, p].ravel()
        for j, key in enumerate('AB'):
            v = solve(matrices[j][p], cap, limits[j, :, p], gaps[j, :, p])
            independent[j, p] = v.any() or not wrong[j, p]
            codes[key][p] = v * np.sign(c[p])
        if not independent[:, p].all():
            continue
        v = solve(a, cap, b, t)
        if not v.any():
            continue
        possible[p] = True
        codes['J'][p] = v * np.sign(c[p])
        alt = solve(a, cap * (v == 0), b, t)
        codes['D'][p] = alt * np.sign(c[p])
        if both[p]:
            shared[p] = ((a[t > 0] > 0).all(0) & (v > 0)).any()
    joint = possible
    dual = joint & both
    alternate = (codes['D'] != 0).any(1)
    claims = (gaps[:, :, joint] > 0).any((0, 2)).reshape(-1, 3).any(1)
    count = dict(wrong=wrong.sum(1).tolist(), need=int(active.sum()), both=int(both.sum()),
                 individual=int(independent.all(0).sum()), possible=int(possible.sum()),
                 individual_two=int((independent.all(0) & both).sum()),
                 possible_two=int((possible & both).sum()), joint=int(joint.sum()),
                 dual=int(dual.sum()), shared=int(shared.sum()), families=int(claims.sum()),
                 disjoint=int(alternate.sum()), disjoint_two=int((alternate & dual).sum()))
    return codes, count


def main(out, name, pin):
    enable()
    docs, rows, q, d = panel(False)
    idf, unit = calibration('j18', ROUTE)
    views = [view(docs, d, rows, q, idf), view(docs, d, rows, q, idf, (name, pin), 'B')]
    problems = [requirements(r, b / unit) for r, b, _ in views]
    src, records = fit_heads()
    _, prior = verified('j30', CERT)
    results = {}
    for seed in SEEDS:
        inputs = [backbone(src, records, seed, v[2], False, i == 0)[2:]
                  for i, v in enumerate(views)]
        c = inputs[0][1]
        check(np.array_equal(c, inputs[1][1]), 'Different document bank')
        matrices = [matrix(*v[2][2:4], u, c)
                    for v, (u, _) in zip(views, inputs, strict=True)]
        codes, counts = intersect(matrices, problems, c)
        check((codes['A'] != 0).any(1).sum() ==
              prior['results'][str(seed)]['W']['repaired'], 'Replay count')
        stats = {}
        for k, code in codes.items():
            stats[k] = []
            for j, (r, b, data) in enumerate(views):
                rec, _, fixed, change = evaluate(r, b, unit, *data[2:4], inputs[j][0], code)
                lim, target = problems[j]
                eligible = code.any(1) & target.any(0)
                rec.update(required=int(eligible.sum()), breaches=int((change > lim + 1e-6).sum()))
                if k in 'JD' or k == 'AB'[j]:
                    check(not rec['breaches'] and not any(rec['lost']) and not rec['broken']
                          and fixed[eligible].all(), 'Unrealized certificate')
                stats[k].append(rec)
        ok = counts['joint'] >= 12 and counts['families'] >= 6 and counts['dual'] >= 5
        results[str(seed)] = dict(counts=counts, stats=stats, admitted=ok)
        np.savez(out / f'{seed}.npz', **codes, c=c, ua=inputs[0][0], ub=inputs[1][0])
        print(seed, counts)
    save(out / 'summary.json', dict(results=results, view=[name, pin], unit=unit,
                                    admitted=all(v['admitted'] for v in results.values())))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
