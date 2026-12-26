"""L1.13: verify agreement on C before spending any student training budget."""

from pathlib import Path
import time

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l15_scale import verify_trace
from l15_slates import OUT
from l111_eval import interval
from l113_score import CUT, DRAWS, evaluate
from l113_split import PARENT, assignment, covered, sides
from l113_teacher import load, solve, teachers

ROUNDS = 16
CONTROL = ('base', 'mean', 'single', 'random', 'top', 'shrink', 'pooled')


def linkage(db):
    """Conservatively connect original components sharing any supervision family."""
    e, g = db['edges'], db['g']
    qgroup = np.full(e[:, :2].max() + 1, -1, int)
    qgroup[e[:, :2].ravel()] = np.repeat(g, 2)
    check(np.array_equal(qgroup[e[:, 0]], g) and np.array_equal(qgroup[e[:, 1]], g), 'Components')
    i, j = db['rows'][:, :2].astype(int).T
    left = np.r_[qgroup[i], np.repeat(g, 2)]
    right = g.max() + 1 + db['family'][np.r_[j, e[:, 2:].ravel()]]
    n = right.max() + 1
    graph = sparse.csr_matrix((np.ones(len(left)), (left, right)), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def setup():
    files = ('l1-13-consensus.md', 'l113_split.py', 'l113_expand.py',
             'l113_teacher.py', 'l113_score.py', 'l113_run.py')
    return dict(parent=PARENT, files={k: digest(Path(__file__).with_name(k)) for k in files},
                inventory=digest(OUT / 'inventory.json'), extra=digest(OUT / 'extra.json'),
                rounds=ROUNDS, start=11300, cut=CUT, draws=DRAWS)


def round_trip(db, fit, linear, seed):
    bucket = assignment(db['family'], seed)
    e, p = db['edges'], db['pairs']
    side, full = sides(e, bucket), sides(p, bucket)
    pools = dict(cross=(e[:, :2].ravel(), np.repeat(side, 2)), broad=(p[:, 0], full))
    solutions, errors = {}, []
    for key, (_, who) in pools.items():
        for k in range(3):
            for kind, use in [('single', who == k), ('both', (who != k) & (who >= 0))]:
                value, err = solve(linear[key], use, len(fit['ids']))
                solutions[key, kind, k] = value
                errors.append(err)
    results = []
    for c in range(3):
        a, b = (c + 1) % 3, (c + 2) % 3
        masks = {k: covered(e, side, ids, bins, c) for k, (ids, bins) in pools.items()}
        for name in ('cross', 'broad', 'common'):
            key = 'broad' if name == 'common' else name
            subset = masks[key] if name != 'common' else masks['broad'] & masks['cross']
            check(subset.any(), 'No joint support')
            check((bucket[e[subset, 2:]] == c).all(), 'C leakage')
            values = evaluate(fit, subset, solutions[key, 'single', a], solutions[key, 'single', b],
                              solutions[key, 'both', c], seed * 3 + c)
            results.append((name, dict(**values, ix=np.flatnonzero(subset), group=db['g'][subset],
                                       seed=np.full(subset.sum(), seed), c=np.full(subset.sum(), c))))
    return results, max(errors)


def summarize(rows, links):
    keys = [k for k in rows if k not in ('seed', 'group', 'ix', 'c')]
    group, idx = np.unique(rows['group'], return_inverse=True)
    size = np.bincount(idx)
    macro = {k: np.bincount(idx, weights=rows[k]) / size for k in keys}
    core = {k: interval(macro['agree'] - macro[k]) for k in CONTROL}
    reps = []
    for seed in np.unique(rows['seed']):
        take = rows['seed'] == seed
        _, codes = np.unique(rows['group'][take], return_inverse=True)
        reps.append([float((np.bincount(codes, weights=rows[k][take]) / np.bincount(codes)).mean())
                     for k in ('agree', 'base', 'mean')])
    reps = np.asarray(reps)
    _, clusters = np.unique(links[group], return_inverse=True)
    counts = np.bincount(clusters)
    small = clusters != np.argmax(counts)
    sensitivity = {}
    for k in ('base', 'mean', 'random'):
        change = macro['agree'] - macro[k]
        sensitivity[k] = dict(excluding_largest=float(change[small].mean()) if small.any() else None,
                              equal_linked=float((np.bincount(clusters, weights=change) / counts).mean()))
    return dict(means={k: float(v.mean()) for k, v in macro.items()}, comparison=core,
                groups=len(group), active_groups=int((macro['active'] > 0.).sum()),
                unique=len(np.unique(rows['ix'])), observations=len(idx),
                repeats=reps.tolist(), positive=int((reps[:, 0] > reps[:, 1:].max(1)).sum()),
                linked=len(counts), largest=int(counts.max()), sensitivity=sensitivity)


def gates(s):
    return dict(effective=s['active_groups'] >= 100, gain=s['comparison']['base']['mean'] >= .005,
                controls=all(s['comparison'][k]['ci'][0] > 0. for k in CONTROL), repeated=s['positive'] >= 12)


def main():
    from clearml import Task

    torch.set_num_threads(2)
    idle()
    cfg = setup()
    check(not (OUT / 'lock.json').exists(), 'Existing run')
    src, fit, db, docs, lex = load()
    links = linkage(db)
    idle()
    linear = teachers(src, fit, db, docs, lex, 'cuda')
    bind(OUT / 'lock.json', cfg)
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.13 Cross-pool transfer',
                     auto_connect_frameworks={'detect_repository': False, 'pytorch': False,
                                              'matplotlib': False},
                     auto_connect_arg_parser=False, auto_resource_monitoring=False,
                     reuse_last_task_id=False)
    rows = {k: [] for k in ('cross', 'broad', 'common')}
    metrics, residuals = {}, []
    start = time.monotonic()
    try:
        task.connect(cfg)
        for i in range(ROUNDS):
            results, err = round_trip(db, fit, linear, cfg['start'] + i)
            residuals.append(err)
            for key, data in results:
                rows[key].append(data)
            for metric in ('base', 'agree', 'active', 'mean', 'random'):
                value = float(np.concatenate([r[metric] for r in rows['broad'][-3:]]).mean())
                metrics.setdefault('broad-' + metric, []).append(value)
                task.get_logger().report_scalar('broad', metric, value, iteration=i)
            print('completed', i + 1, 'elapsed', round(time.monotonic() - start, 2))
    finally:
        task.close()
    trace = verify_trace(dict(losses=metrics))
    summary, files = {}, {}
    for name, batches in rows.items():
        merged = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
        summary[name] = summarize(merged, links)
        path = OUT / (name + '.npz')
        check(not path.exists(), 'Already scored')
        np.savez_compressed(path, **merged)
        files[name] = digest(path)
        print(name, summary[name]['means'], summary[name]['active_groups'])
    checks = gates(summary['broad'])
    bind(OUT / 'report.json', dict(lock=digest(OUT / 'lock.json'), summary=summary,
                                   files=files, checks=checks, advance=all(checks.values()),
                                   trace=trace, fold_metrics=metrics, residual=max(residuals),
                                   seconds=time.monotonic() - start))
    print(checks)


if __name__ == '__main__':
    main()
