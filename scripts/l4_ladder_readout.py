"""Unconditional top-three replay: shortlist coverage is not retrieval."""

from pathlib import Path
import sys

import numpy as np

from l4_axis_fit import SEEDS
from l4_kp_eval import frozen
from l4_ladder import load, prefix, retrieve
from l4_ladder_bank import panels
from l4_ladder_contrast import estimate, grouped
from l4_repair import verified
from l4_run import check, save
from l4_switch import cost


def top(c, order):
    selected = np.zeros_like(c)
    ix = order[:, :3]
    np.put_along_axis(selected, ix, np.take_along_axis(c, ix, 1), 1)
    check(((selected != 0).sum(1) == 3).all(), 'Inconsistent budget')
    return selected


def contrast(a, b, denom, groups, n, draws):
    counts = grouped(denom, groups, n)
    delta = grouped(a.astype(float) - b.astype(float), groups, n)
    num = delta[draws].sum(1)
    den = counts[draws].sum(1)
    effect = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
    return dict(shared=int((a & b).sum()), left=int((a & ~b).sum()),
                right=int((b & ~a).sum()), neither=int((denom & ~(a | b)).sum()),
                diff=estimate(np.r_[delta.sum() / counts.sum(), effect]))


def audit(folder, orders, run, ref, routes, i, rows, unit, rng):
    extra = load(folder, f'contrast{i}')
    panel = load(run, f'panel{i}')
    table = load(routes, 'docs')
    queries = [load(routes, f'q{j}') for j in (i, i + 1)]
    q = [prefix(t, 32) for t in queries]
    bases = [t['base'] for t in queries]
    y = prefix(table, 96)
    n = len(panel['baseline'])
    draws = rng.integers(n, size=(10000, n))
    report, deltas = {}, {}
    for model in 'GMPS':
        scores = []
        seed_stats = []
        for seed in SEEDS:
            order = load(orders, str(seed))[model]
            code = top(table[str(seed)][:, :96], order)
            if model == 'G':
                check(np.array_equal(code, table[f'g{seed}']), 'G code drift')
            u = [t[str(seed)][:, :32] for t in queries]
            stats, m, _ = retrieve(rows, bases, unit, q, y, u, code, panel['docs'])
            if model == 'G':
                check(stats == ref[f'n{seed}']['stats']['G'], 'Index drift')
            scores.append(m)
            seed_stats.append(stats)
        delta = (np.mean(scores, axis=0) - panel['baseline'])[:, :2]
        deltas[model] = np.vstack((delta.mean(0), delta[draws].mean(1)))
        report[model] = dict(seeds=seed_stats, effect=list(map(estimate, deltas[model].T)))
    report['G-S'] = list(map(estimate, (deltas['G'] - deltas['S']).T))
    safe = np.hstack([panel[f'n{s}_safe'] for s in SEEDS])
    families = np.tile(panel['own'] // 3, len(SEEDS))
    for k in (3, 12):
        coverage = []
        for m in 'GS':
            depth = np.hstack([extra[f'n{s}_{m}'] for s in SEEDS])
            check(np.array_equal(depth > 0, safe), 'Selector denominator')
            coverage.append(safe & (depth <= k))
        report[str(k)] = contrast(*coverage, safe, families, n, draws)
    return report


def main(out, name, pin):
    folder, info = verified(name, pin)
    orders, meta = verified(*info['source'])
    run, prior = verified(*meta['source'])
    routes, stage = verified(*prior['source'])
    bank, replay = verified(*stage['source'])
    docs, d, queries, _, _, unit, _, _, groups = panels(*replay['source'])
    check(unit == stage['unit'] and groups == stage['groups'], 'Wrong queries')
    rng = np.random.default_rng(41851)
    results = {}
    for label, i in [('seen', 0), ('unseen', 2)]:
        rows = queries[i:i + 2]
        ref = prior['results'][label]
        result = audit(folder, orders, run, ref, routes, i, rows, unit, rng)
        work = []
        for j, r in enumerate(rows):
            q = load(bank, f'q{i + j}')
            base, w1, w2 = frozen(docs, r, q, d)
            check(np.array_equal(base['F'], load(routes, f'q{i + j}')['base']),
                  'Baseline replay')
            work.extend((w1 + w2).reshape(-1, 3)[:, :2].ravel())
        result['base'] = cost(work)
        results[label] = result
    save(out / 'summary.json', dict(source=[name, pin], results=results))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
