"""L4.18 TRAIN: independent attainability, legal triples and full retrieval."""

from pathlib import Path
import sys

import numpy as np
from scipy import sparse

from l4_abstain import split
from l4_axis_fit import SEEDS
from l4_choice_eval import losses
from l4_joint import evaluate, requirements
from l4_ladder_bank import panels
from l4_ladder_solve import ablate, cohort, triple
from l4_ps_eval import measures
from l4_repair import verified
from l4_run import check, save
from l4_switch import cost

ROUTES = {'n': (32, 96), 'q': (128, 96), 'd': (32, 384), 'w': (128, 384)}


def load(path, label):
    with np.load(path / f'{label}.npz', allow_pickle=False) as z:
        return dict(z)


def pool(folder, label):
    z = load(folder, label + '_pool')
    data = np.ones(len(z['ids']), np.int32)
    return sparse.csr_matrix((data, z['ids'], z['ptr']),
                             shape=(len(z['ptr']) - 1, 32768))


def matrix(x, values):
    i, j = np.nonzero(values)
    return sparse.csr_matrix((values[i, j], (i, x['keys'][i, j])),
                             shape=(len(values), 32768))


def prefix(table, width):
    return dict(keys=table['keys'][:, :width], weights=table['live'][:, :width])


def matches(q, d, docs, own, gap):
    pairs = np.stack([(x @ d.T).toarray() for x in q])
    found = pairs[:, own, docs].T
    rotated = pairs[:, (own + 3) % len(pairs[0]), docs].T
    return ((found >= gap).all(1), (rotated >= gap).all(1),
            (found > 0).all(1), (rotated > 0).all(1))


def retrieve(rows, bases, unit, x, y, u, code, cohort_docs):
    stats, metrics, hits, work = [], [], [], []
    idx = split(y, code)
    for r, f, query, weights in zip(rows, bases, x, u, strict=True):
        rec, m, fixed, inc = evaluate(r, f, unit, query, y, weights, code)
        rec['pairs'] = losses(r, f, f + unit * inc)
        visits = split(query, weights).sign() @ np.diff(idx.tocsc().indptr)
        check(visits.sum() == rec['visits'], 'Cost mismatch')
        work.extend(visits.reshape(-1, 3)[:, :2].astype(int).ravel())
        metrics.append(m)
        hits.append(fixed)
        stats.append(rec)
    repaired = np.logical_and(*hits)
    check(repaired.sum() == repaired[cohort_docs].sum(), 'Dual coverage')
    record = dict(metrics=np.mean(metrics, axis=(0, 1)).tolist(), work=cost(work),
                  lost=np.sum([s['lost'] for s in stats], axis=0).tolist(),
                  postings=int(idx.nnz), dual=int(repaired.sum()),
                  pairs=sum(s['pairs'] for s in stats),
                  broken=sum(s['broken'] for s in stats))
    return record, np.mean(metrics, axis=0), repaired[cohort_docs]


def diagnose(q, y, u, c, problem, g=None, e=None):
    limit, docs, own, gaps = problem
    mat = sparse.vstack([matrix(t, v) for t, v in zip(q, u, strict=True)],
                        format='csc', dtype=float)
    n = len(u[0])
    check((c >= -127).all(), 'Precision')
    code = np.zeros_like(c)
    records = []
    for p, i, gap in zip(docs, own, gaps, strict=True):
        slots = y['keys'][p]
        values = mat[:, slots].toarray()
        target = np.array([i, i + n])
        live = c[p] != 0
        record = ablate(values[target], c[p], gap)
        gain = np.maximum(values * c[p], 0.) / 127.
        focus = gain[target]
        control = gain[(i + 3) % n + np.array([0, n])]
        record['rotated'] = (control.sum(1) >= gap).all()
        record['rot3'] = triple(control, gap, live) is not None
        record['separate'] = (np.sort(focus)[:, -3:].sum(1) >= gap).all()
        joint = triple(focus, gap, live)
        record['joint'] = joint is not None
        bound = limit[:, p]
        # Omit rows where even the full nonnegative sum cannot hurt.
        relevant = gain.sum(1) > bound
        safe = None
        if joint is not None:
            safe = triple(focus, gap, live, gain[relevant], bound[relevant])
        record['safe'] = safe is not None
        if safe is not None:
            code[p, safe] = c[p, safe]
            delta = gain[:, safe].sum(1)
            check((delta <= bound).all() and (delta[target] >= gap).all(),
                  'Unsafe solution')
        if g is not None:
            pick = g[p] != 0
            delta = gain[:, pick].sum(1)
            record['G'] = (delta[target] >= gap).all()
            record['clean'] = record['G'] and (delta <= bound).all()
            record['opened'] = record['G'] and e[p]
            check(not record['G'] or record['joint'], 'G bound')
            check(not record['clean'] or record['safe'], 'Safe G bound')
        check(not record['joint'] or record['actual'], 'All-key bound')
        records.append(record)
    return code, {k: np.array([r[k] for r in records], bool) for k in records[0]}


def audit(out, src, bank, rows, offset, unit, prior):
    d = load(src, 'docs')
    labels = [f'q{i}' for i in (offset, offset + 1)]
    queries = [load(src, k) for k in labels]
    bases = [z['base'] for z in queries]
    problem = cohort([requirements(r, f / unit)
                      for r, f in zip(rows, bases, strict=True)])
    _, docs, own, gaps = problem
    native = matches([pool(bank, k) for k in labels], pool(bank, 'docs'),
                     docs, own, gaps)
    data = dict(docs=docs, own=own, gaps=gaps, native=native[0],
                shuffled=native[1], anykey=native[2], randomkey=native[3],
                ceiling=(gaps <= 3.).all(1),
                baseline=np.mean([measures(f, r) for f, r in
                                  zip(bases, rows, strict=True)], axis=0))
    totals = dict(asked=len(docs), labels=sum(len(r['positive']) for r in rows[0]
                                             if r['side'] != 2),
                  f=data['baseline'].mean(0).tolist())
    for arm, (a, b) in ROUTES.items():
        x = [prefix(z, a) for z in queries]
        y = prefix(d, b)
        raw, rot, _, _ = matches([matrix(t, t['weights'].astype(int)) for t in x],
                                 matrix(y, y['weights'].astype(int)), docs, own, gaps)
        data[arm + '_raw'] = raw
        data[arm + '_rot'] = rot
        check((~raw | data['native']).all(), 'Impossible raw support')
        for seed in SEEDS:
            key = arm + str(seed)
            u = [z[str(seed)][:, :a] for z in queries]
            c = d[str(seed)][:, :b]
            g, e = d[f'g{seed}'], d[f'e{seed}']
            check(((g == 0) | (g == c[:, :96])).all() and
                  ((g != 0).sum(1) == 3).all(), 'G is not a triple')
            narrow = arm == 'n'
            code, flags = diagnose(x, y, u, c, problem, g if narrow else None, e)
            check((~flags['aligned'] | raw).all(), 'Sign envelope')
            stats = {}
            alternatives = dict(H=c, oracle=code)
            if narrow:
                alternatives.update(G=g, E=g * e[:, None])
            for model, proposed in alternatives.items():
                result, metrics, fixed = retrieve(rows, bases, unit, x, y, u,
                                                  proposed, docs)
                stats[model] = result
                data[key + '_metrics' + model] = metrics
                flags['real' + model] = fixed
                if model == 'oracle':
                    check(np.array_equal(fixed, flags['safe']) and
                          result['postings'] == 3 * int(fixed.sum()) and
                          not result['pairs'] and not any(result['lost']),
                          'Shared witness failed')
            if narrow and offset == 0:
                ref = prior[str(seed)]
                check(ref['asked'] == len(docs) and
                      ref['possible'] == flags['G'].sum() and
                      ref['opened'] == flags['opened'].sum(), 'Fit replay')
                for k in ('work', 'dual', 'lost', 'pairs'):
                    check(stats['E'][k] == ref['stats']['E'][k], 'Index replay')
                check(np.allclose(stats['E']['metrics'], ref['stats']['E']['metrics'],
                                  rtol=0., atol=1e-14), 'Ranking drift')
            for k, v in flags.items():
                data[key + '_' + k] = v
            counts = {k: int(v.sum()) for k, v in flags.items()}
            totals[key] = dict(stats=stats, counts=counts)
            data[key + '_code'] = code
            print(offset, key, counts, flush=True)
    for lower, upper in [('n', 'q'), ('n', 'd'), ('q', 'w'), ('d', 'w')]:
        for seed in SEEDS:
            for k in ('actual', 'joint', 'aligned', 'unsigned'):
                suffix = str(seed) + '_' + k
                check((~data[lower + suffix] | data[upper + suffix]).all(),
                      'Non-nested reachability')
    np.savez(out / f'panel{offset}.npz', **data)
    return totals


def main(out, name, pin):
    src, info = verified(name, pin)
    bank, old = verified(*info['source'])
    _, receipt = verified(*old['source'])
    _, _, rows, _, _, unit, _, _, groups = panels(*old['source'])
    check(unit == info['unit'] and groups == info['groups'], 'Environment')
    results = {key: audit(out, src, bank, rows[i:i + 2], i, unit, receipt['results'])
               for key, i in [('seen', 0), ('unseen', 2)]}
    save(out / 'summary.json', dict(results=results, source=[name, pin]))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
