"""Post hoc L4.18 attribution; no fitting, selection, or new questions."""

from pathlib import Path
import sys

import numpy as np
from scipy import sparse

from l4_axis_fit import SEEDS
from l4_joint import requirements
from l4_ladder import ROUTES, load, matrix, prefix
from l4_ladder_bank import panels
from l4_ladder_solve import cohort, triple
from l4_repair import verified
from l4_run import check, save

DEPTHS = (3, 6, 12, 24, 48, 96)


def first(order, gain, target, gap, bound, valid):
    relevant = gain.sum(1) > bound
    protect = gain[relevant]
    rank = np.argsort(order)
    for k in DEPTHS:
        mask = valid & (rank < k)
        if triple(gain[target], gap, mask, protect, bound[relevant]) is not None:
            return k
    raise ValueError('Missed an existing protected triple')


def contrast(seed, arm, queries, d, panel, limit, orders):
    a, b = ROUTES[arm]
    key = arm + str(seed) + '_'
    q = sparse.vstack([matrix(prefix(t, a), t[str(seed)][:, :a])
                       for t in queries], format='csc', dtype=float)
    n = q.shape[0] // 2
    keys, c = d['keys'][:, :b], d[str(seed)][:, :b]
    records = []
    for j, (p, i, gap) in enumerate(zip(panel['docs'], panel['own'],
                                         panel['gaps'], strict=True)):
        target = i + np.array([0, n])
        reverse = target + 1 - 2 * (i % 3)
        raw = q[:, keys[p]].toarray()
        gain = np.maximum(raw * c[p], 0.) / 127.
        yes, no = gain[target].sum(1), gain[reverse].sum(1)
        check((yes >= gap).all() == panel[key + 'actual'][j], 'Positive replay')
        record = dict(opposite=(no >= gap).all(), favors=(yes > no).all(),
                      inverted=(yes < no).all(), decisive=(yes >= gap).all()
                      and (yes > no).all())
        if arm == 'n':
            selected = d[f'g{seed}'][p] != 0
            hit = gain[target][:, selected]
            touch = (raw[target][:, selected] != 0).any(1).all()
            good = (hit.sum(1) >= gap).all()
            check(good == panel[key + 'G'][j], 'Selector replay')
            record.update(no_touch=not touch,
                          misaligned=touch and not hit.any(1).all(),
                          short=hit.any(1).all() and not good,
                          shared=hit.all(0).any())
            protected = panel[key + 'safe'][j]
            for model, indices in orders.items():
                depth = 0
                if protected:
                    depth = first(indices[p], gain, target, gap, limit[:, p], c[p] != 0)
                record[model] = depth
            check((record['G'] == 3) == panel[key + 'clean'][j], 'G certificate')
        records.append(record)
    return {k: np.asarray([r[k] for r in records]) for k in records[0]}


def estimate(values):
    keep = np.isfinite(values[1:])
    check(np.isfinite(values[0]) and keep.any(), 'Undefined ratio')
    lo, hi = np.quantile(values[1:][keep], [.025, .975])
    return [float(values[0]), float(lo), float(hi), int((~keep).sum())]


def grouped(values, groups, size):
    return np.bincount(groups, weights=values.astype(float), minlength=size)


def ratios(panel, extra, rng):
    n = len(panel['baseline'])
    draws = rng.integers(n, size=(10000, n))
    groups = np.tile(panel['own'] // 3, len(SEEDS))

    def rate(numer, denom):
        a = grouped(numer, groups, n)
        b = grouped(denom, groups, n)
        top = np.r_[a.sum(), a[draws].sum(1)]
        bot = np.r_[b.sum(), b[draws].sum(1)]
        return np.divide(top, bot, out=np.full_like(top, np.nan), where=bot > 0)

    def join(arm, field, source=panel):
        return np.concatenate([source[f'{arm}{s}_{field}'] for s in SEEDS])

    all_docs = np.ones(len(groups), bool)
    rates = {}
    for arm in ROUTES:
        for k in ('actual', 'joint', 'safe', 'rot3'):
            rates[arm + '_' + k] = rate(join(arm, k), all_docs)
        for k in ('opposite', 'favors', 'inverted', 'decisive'):
            rates[arm + '_' + k] = rate(join(arm, k, extra), all_docs)
        rates[arm + '_direction'] = rates[arm + '_actual'] - rates[arm + '_opposite']
        rates[arm + '_net'] = rates[arm + '_joint'] - rates[arm + '_rot3']
    joint, safe = join('n', 'joint'), join('n', 'safe')
    g = join('n', 'G')
    rates['retention'] = rate(g, joint)
    rates['safe_retention'] = rate(join('n', 'clean'), safe)
    rates['opened'] = rate(join('n', 'opened'), g)
    rates['feasible_gap'] = rate(joint, np.tile(panel['ceiling'], len(SEEDS)))
    for arm in 'qdw':
        for k in ('safe', 'joint', 'net'):
            rates[arm + '_diff_' + k] = rates[arm + '_' + k] - rates['n_' + k]
    for model in 'GMPS':
        depth = join('n', model, extra)
        for k in DEPTHS:
            rates[f'{model}{k}'] = rate((depth > 0) & (depth <= k), safe)
    for model in 'MPS':
        rates['G-' + model] = rates['G3'] - rates[model + '3']
    for arm, model in [('n', 'G'), ('n', 'E'), ('n', 'H'), ('n', 'oracle'),
                       ('q', 'oracle'), ('d', 'oracle'), ('w', 'oracle')]:
        metrics = np.mean([panel[f'{arm}{s}_metrics{model}'] for s in SEEDS], axis=0)
        for k, delta in zip(('d10', 'r100'), (metrics - panel['baseline']).T[:2],
                            strict=True):
            rates[f'{arm}_{model}_{k}'] = np.r_[delta.mean(), delta[draws].mean(1)]
    return rates


def audit(out, offset, src, run, priorities, rows, unit, rng):
    panel = load(run, f'panel{offset}')
    d = load(src, 'docs')
    queries = [load(src, f'q{i}') for i in (offset, offset + 1)]
    problem = [requirements(r, z['base'] / unit)
               for r, z in zip(rows, queries, strict=True)]
    limit, docs, own, gaps = cohort(problem)
    check(all(np.array_equal(panel[k], v) for k, v in
              [('docs', docs), ('own', own), ('gaps', gaps)]), 'Cohort change')
    extra = {}
    for seed in SEEDS:
        orders = load(priorities, str(seed))
        for arm in ROUTES:
            record = contrast(seed, arm, queries, d, panel, limit, orders)
            extra.update({f'{arm}{seed}_{k}': v for k, v in record.items()})
    np.savez(out / f'contrast{offset}.npz', **extra)
    return ratios(panel, extra, rng)


def main(out, name, pin):
    priorities, info = verified(name, pin)
    run, old = verified(*info['source'])
    src, routes = verified(*old['source'])
    _, replay = verified(*routes['source'])
    _, _, rows, _, _, unit, _, _, groups = panels(*replay['source'])
    check(unit == routes['unit'] and groups == routes['groups'], 'Panel mismatch')
    rng = np.random.default_rng(418)
    results = {}
    for label, i in [('seen', 0), ('unseen', 2)]:
        results[label] = audit(out, i, src, run, priorities, rows[i:i + 2], unit, rng)
    results['delta'] = {k: v - results['seen'][k] for k, v in results['unseen'].items()}
    estimates = {label: {k: estimate(v) for k, v in r.items()}
                 for label, r in results.items()}
    save(out / 'summary.json', dict(source=[name, pin], results=estimates))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
