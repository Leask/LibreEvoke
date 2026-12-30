"""Cross-fitted document priors with an exactly invariant intent contrast."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l115_run import inputs
from l123_run import compare, margins, prepare, universe
from l131_dense import cosine

PARENT = '8aa31d82f322552ac436838020c9eaa518309b9edf873c31ed3bf69c7ae15b2e'
SEED = 13301


def config():
    files = ['l1-33-reference.md', 'l133_run.py', 'test_l133.py']
    check(digest(Path('../dense-v131/results/dual.json')) == PARENT, 'Parent drift')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, seed=SEED)


def priors(x):
    check(x.shape[0] >= 10 and np.isfinite(x).all(), 'Bad reference')
    local = .5 * np.partition(x, -10, axis=0)[-10:].mean(0)
    return local, .5 * x.mean(0)


def partition(keys, folds, linked, block):
    train = folds != block
    check(not np.intersect1d(linked[train], linked[~train]).size, 'Shared cluster')
    q = np.unique(keys[train, 0])
    d = np.unique(keys[~train, 1])
    check(not np.intersect1d(q, keys[~train, 0]).size, 'Shared query')
    check(not np.intersect1d(d, keys[train, 1]).size, 'Shared product')
    return q, d


def dense_tables(keys):
    tables = {}
    with chdir('../dense-v131'):
        files = receipt('dual')['files']
        for role, col in [('query', 0), ('document', 1)]:
            table = np.zeros((keys[:, col].max() + 1, 4096), 'f')
            seen = np.zeros(len(table), bool)
            for name, sha in files.items():
                if not name.startswith(role + '-'):
                    continue
                path = DATA / (name + '.npz')
                check(digest(OUT / (name + '.json')) == sha, 'Bad receipt')
                check(digest(path) == receipt(name)['sha'], 'Bad matrix')
                with np.load(path, allow_pickle=False) as z:
                    ids = z['ids']
                    check(not seen[ids].any(), 'Duplicate shard')
                    table[ids] = z['x']
                    seen[ids] = True
            check(seen[keys[:, col]].all(), 'Missing endpoint')
            tables[role] = table
    q, d = tables.values()

    def matrix(a, b):
        return q[a].astype(float) @ d[b].astype(float).T

    return cosine(q, d, keys), matrix


def scores(db, pairs, small, dense, matrix):
    mask = np.ones(len(pairs), bool)
    if dense:
        mask[:] = False
        mask[db['dual']] = True
        base, matrix = dense_tables(pairs[mask])
    else:
        base = db['sem'] + db['bm']
    keys = pairs[mask]
    folds = db['block'][mask]
    linked = db['links'][db['group'][mask]]
    adjusted = {k: np.full(len(pairs), np.nan)
                for k in ('learned', 'shuffled', 'global', 'opposite', 'frozen')}
    stats = []
    for block in ([1] if small else np.unique(folds)):
        q, d = partition(keys, folds, linked, block)
        values = [priors(matrix(q, d[i:i + 256])) for i in range(0, len(d), 256)]
        local, broad = (np.concatenate(v) for v in zip(*values))
        shuffle = np.random.default_rng(SEED + block).permutation(local)
        ix = folds == block
        col = np.searchsorted(d, keys[ix, 1])
        offsets = dict(learned=local, shuffled=shuffle, opposite=-local,
                       frozen=np.zeros_like(local), **{'global': broad})
        for k, v in offsets.items():
            adjusted[k][np.flatnonzero(mask)[ix]] = base[ix] - v[col]
        stats.append([int(block), len(q), len(d), float(local.mean()), float(local.std())])
    return adjusted, stats


def run(small):
    db = prepare()
    with chdir('../exchange-v115'):
        src, f, raw, docs, lex = inputs()
    pairs, _, _ = universe(raw['rows'], raw['edges'].astype(int))
    check(np.array_equal(db['ids'], pairs[:, 1]), 'Alignment')

    def matrix(a, b):
        s = src[0][0][a].astype(float) @ docs[b].astype(float).T
        t = src[2][0][a].astype(float) @ lex[b].astype(float).T
        return s.toarray() + float(f['alpha']) * t.toarray()

    report = {}
    for dense in (False, True):
        arms, stats = scores(db, pairs, small, dense, matrix)
        for key in (['dual'] if dense else ['dual', 'ordinary']):
            ix = db[key]
            if small:
                ix = ix[db['block'][ix[:, 0]] == 1]
            m = {k: margins(v, ix) for k, v in arms.items()}
            for u in m.values():
                check(np.isfinite(u).all(), 'Missing score')
                if key == 'dual':
                    check(np.allclose(u.sum(1), m['frozen'].sum(1), rtol=0., atol=1.e-12),
                          'Contrast changed')
            name = 'dense' if dense else key
            rep = compare(m, db['group'][ix[:, 0]], db['links'], key == 'dual')
            if not small:
                expected = dict(dual=3040, dense=3066, ordinary=320852)[name]
                check(rep['arms']['frozen']['wins'] == expected, 'Parent count')
            report[name] = dict(rep, stats=stats)
            print(name, {k: round(v['mean'] * 100, 5) for k, v in rep['arms'].items()})
    return report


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.33 Reference correction',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for name in ('dual', 'ordinary', 'dense'):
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
