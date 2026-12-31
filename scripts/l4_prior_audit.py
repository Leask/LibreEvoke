"""L4.19: paired family comparisons on frozen docs and real sparse walks."""

from pathlib import Path
import sys

import numpy as np

from l4_axis_fit import SEEDS
from l4_ladder import load, prefix, retrieve
from l4_ladder_readout import top
from l4_prefix import prefixes
from l4_prior_bank import walk
from l4_prior_fit import MODELS
from l4_prior_labels import constraints, legal, queries, read_rows
from l4_ps_eval import measures
from l4_repair import verified
from l4_run import check, save


def interval(values, draws, denom=None):
    def totals(x):
        return np.r_[x.sum(), x[draws].sum(1)]

    if denom is None:
        denom = np.ones_like(values)
    a, b = totals(values), totals(denom)
    if b[0] == 0:
        return None
    sample = a[1:][b[1:] > 0] / b[1:][b[1:] > 0]
    lo, hi = np.quantile(sample, [.025, .975])
    return [float(a[0] / b[0]), float(lo), float(hi), int((b == 0).sum())]


def compare(data):
    size = len(data['F'])
    draws = np.random.default_rng(419).integers(size, size=(10000, size))
    safe = data['safe']
    ans = {'opportunities': safe.sum(0).tolist()}
    for arm in MODELS:
        ans[arm] = dict(prefix=data[arm].sum(0).tolist())
        for mode in ('full', 'gate'):
            value = data[mode + arm]
            ans[arm][mode] = value.mean(0).tolist()
            for ref in ('F', 'G', 'S', 'R', 'X', 'Z'):
                if ref == arm or (ref != 'F' and arm != 'C'):
                    continue
                other = data['F' if ref == 'F' else mode + ref]
                ans[arm][mode + '-' + ref] = [interval(col, draws)
                                               for col in (value - other).T]
        if arm != 'C':
            delta = data['C'] - data[arm]
            ans[arm]['contrast'] = [interval(delta[:, i], draws, safe[:, i])
                                    for i in range(delta.shape[1])]
    return ans


def verify_path(c, path):
    check(path.shape == (len(c), 3) and (np.diff(np.sort(path.astype(int))) > 0).all()
          and (path >= 0).all() and (path < c.shape[1]).all()
          and np.take_along_axis(c, path, axis=1).all(), 'Invalid triple')


def audit(out, label, folder, table, unit, fit, historical=None):
    rows = read_rows(folder, label)
    n = len(rows) // 3
    owners = {doc: i // 3 for i, r in enumerate(rows) if r['side'] != 2
              for doc in r['positive']}
    batch = queries(folder, label)
    ids = np.arange(len(table['keys']))
    problem = constraints(rows, batch, ids, unit)
    both = np.flatnonzero((problem[1] > 0).sum(0) == 2)
    bases = [q['base'] for q in batch]
    x, y = [prefix(t, 32) for t in batch], prefix(table, 96)
    metrics = {'F': np.mean([measures(f, rows)[:, :2] for f in bases], axis=0)}
    data = {k: np.zeros((n, 9), int) for k in [*MODELS, 'safe']}
    results = {}
    for seed in SEEDS:
        paths = load(fit, f'{label}{seed}')
        c = table[str(seed)]
        gate = table[f'E{seed}']
        u = [t[str(seed)] for t in batch]
        check(all(np.array_equal(paths[a], table[f'{a}{seed}']) for a in 'SG'),
              'Reference mutation')
        choices = list(legal(table, batch, ids, problem, seed, both=True))
        protected = np.zeros(len(c), bool)
        counts = {k: np.zeros(len(c), bool) for k in MODELS}
        details = {}
        for p, valid, gap in choices:
            protected[p] = True
            mask = np.repeat([1, gap > 2., len(valid) <= 100], 3)
            data['safe'][owners[p]] += mask
            for arm in MODELS:
                ok = prefixes(valid, paths[arm][p])
                data[arm][owners[p]] += np.tile(ok, 3) * mask
                counts[arm][p] = ok[-1]
        for arm in MODELS:
            verify_path(c, paths[arm])
            code = top(c, paths[arm])
            for mode, mask in [('full', np.ones_like(gate)), ('gate', gate)]:
                key = mode + arm
                rec, m, _ = retrieve([rows, rows], bases, unit, x, y, u,
                                     code * mask[:, None], both)
                check(rec['postings'] == 3 * mask.sum(), 'Changed budget')
                metrics.setdefault(key, []).append(m[:, :2])
                details[key] = rec
                if arm == 'G' and mode == 'gate' and historical is not None:
                    check(np.array_equal(m, historical[seed]), 'Historical ranking drift')
        details['safe'] = len(choices)
        details['gate_safe'] = int((protected & gate).sum())
        # Matched files: rescues and regressions are not independent votes.
        for a in 'SRX':
            details['vs' + a] = [int((counts[b] & ~counts[d]).sum())
                                 for b, d in [('C', a), (a, 'C')]]
        results[str(seed)] = details
        print(label, seed, len(choices), details['fullC']['dual'], flush=True)
    data.update({k: v if k == 'F' else np.mean(v, axis=0) for k, v in metrics.items()})
    np.savez(out / f'family_{label}.npz', **data)
    return dict(asked=len(both), families=n, labels=len(owners), seeds=results,
                comparison=compare(data)), data


def decision(summary):
    comp = summary['comparison']
    mechanism = all(comp[a]['contrast'][2] is not None and
                    comp[a]['contrast'][2][1] > 0 for a in 'SGR')
    ranking = (all(comp['C']['gate-' + a][0][1] > 0 for a in 'FG')
               and comp['C']['gate-F'][1][1] >= -.002)
    budget = True
    for stats in summary['seeds'].values():
        c, g = stats['gateC'], stats['gateG']
        budget &= c['pairs'] <= g['pairs'] and all(
            c['work'][k] <= g['work'][k] for k in ('total', 'p95'))
    return dict(mechanism=mechanism, ranking=ranking, budget=budget,
                promoted=mechanism and ranking and budget)


def main(out, name, pin):
    fit, info = verified(name, pin)
    bank, meta = walk(*info['source'], 'j53')
    table = load(bank, 'docs')
    old, _ = walk(*meta['source'], 'j44')
    ladder, _ = walk(*meta['source'], 'j48')
    results, folds = {}, []
    for label in 'ab':
        historical = {}
        for seed in SEEDS:
            if label == 'a':
                historical[seed] = load(old, f'metrics{seed}')['E']
            else:
                historical[seed] = load(ladder, 'panel2')[f'n{seed}_metricsE']
        results[label], data = audit(out, label, bank, table, meta['unit'],
                                     fit, historical)
        folds.append(data)
    combined = compare({k: np.vstack([z[k] for z in folds]) for k in folds[0]})
    save(out / 'summary.json', dict(source=[name, pin], results=results,
                                    combined=combined, ready=info['ready']))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
