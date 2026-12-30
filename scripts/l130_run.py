"""Equal-support editorial self-supervision on the L1.29 historical review set."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import OUT, receipt
from l115_run import inputs
from l123_run import compare, margins, prepare, universe
from l127_router import match
from l130_budget import METHODS, SEED, evidence, learn, rewrite

PARENT = 'e67e430a464b064a17bf519a52815206fd8d9159d234e197811962c322f83bd2'


def config():
    files = ['l1-30-budget.md', 'l130_budget.py', 'l130_run.py', 'test_l130.py']
    check(digest(Path('../fields-v129/results/fit.json')) == PARENT, 'Parent drift')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, seed=SEED, methods=list(METHODS))


def cost(q, d, keys, weight):
    n = q.shape[1]
    hits = q[keys[:, 0]].multiply(d[keys[:, 1]])
    qf = np.bincount(q.indices, minlength=n)
    df = np.bincount(d.indices, minlength=n)
    return match(q, d, keys) * weight, dict(postings=d.nnz, scanned=int(qf @ df), hits=hits.nnz)


def train(db, use):
    with chdir('../exchange-v115'):
        src, fit, raw, _, title = inputs()
    edge = raw['edges'].astype(int)
    pairs, _, _ = universe(raw['rows'], edge)
    check(np.array_equal(pairs[:, 1], db['ids']), 'Misaligned')
    fields = evidence(pairs, edge, src, title)
    scores, stats = {}, {}
    alpha = float(fit['alpha'])
    for k in use:
        held = db['block'] == k
        train_docs = np.unique(pairs[~held, 1])
        qi, qix = np.unique(pairs[held, 0], return_inverse=True)
        di, dix = np.unique(pairs[held, 1], return_inverse=True)
        check(not np.intersect1d(di, train_docs).size, 'Item leak')
        model = learn(fields, title, train_docs)
        keys = np.column_stack([qix, dix])
        q = src[2][0][qi]

        def score(name, d):
            v, info = cost(q, d, keys, alpha)
            if name == 'frozen':
                check(np.array_equal(db['bm'][held], v), 'BM25 drift')
            output = scores.setdefault(name, np.full(len(pairs), np.nan))
            output[held] = db['sem'][held] + v
            current = stats.setdefault(name, {})
            for field, value in info.items():
                current[field] = current.get(field, 0) + int(value)

        score('frozen', title[di])
        for name, d in rewrite(fields[di], title[di], model, SEED + k):
            score(name, d)
    print(stats)
    return scores, stats


def run(small):
    db = prepare()
    f = db['block']
    use = [1] if small else list(range(5))
    scores, params = train(db, use)
    check(all(np.isfinite(v[np.isin(f, use)]).all() for v in scores.values()), 'Missing score')
    report = {}
    for key in ('dual', 'ordinary'):
        index = db[key]
        index = index[np.isin(f[index[:, 0]], use)]
        groups = db['group'][index[:, 0]]
        report[key] = compare({k: margins(v, index) for k, v in scores.items()}, groups,
                              db['links'], key == 'dual')
        arms = report[key]['arms']
        print(key, len(groups), {k: round(v['mean'] * 100, 4) for k, v in arms.items()})
        if not small:
            check(arms['frozen']['wins'] == (3040 if key == 'dual' else 320852), 'Baseline mismatch')
    return dict(report, params=params)


def main():
    from clearml import Task

    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing run')
    setup = config()
    if mode == 'smoke':
        bind(dest, dict(config=setup, scores=run(True)))
        return
    check(receipt('smoke')['config'] == setup, 'Smoke drift')
    bind(OUT / 'lock.json', setup)
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.30 Title supervision',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for name in ('dual', 'ordinary'):
            for key, stats in report[name]['arms'].items():
                value = stats['mean']
                expected[name + '-' + key] = [value]
                task.get_logger().report_scalar(name, key, value, iteration=0)
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
