"""Index-side bank distillation, without access to the held query."""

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
from l133_run import dense_tables, partition
from l135_run import breakdown, polarity
from l136_imprint import ARMS, SEED, imprint

PARENT = '6b0431999d453d0c59a45f5c02d1d527d6b38a23f6045da568b7bc436fd4bda8'


def config():
    files = ['l1-36-imprint.md', 'l136_imprint.py', 'l136_run.py', 'test_l136.py']
    check(digest(Path('../polarity-v135/results/fit.json')) == PARENT, 'Parent drift')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, seed=SEED)


def run(small):
    db = prepare()
    with chdir('../exchange-v115'):
        src, f, raw, docs, lex = inputs()
    pairs, _, _ = universe(raw['rows'], raw['edges'].astype(int))
    check(np.array_equal(db['ids'], pairs[:, 1]), 'Pair drift')
    mask = np.unique(db['dual'])
    keys = pairs[mask]
    folds = db['block'][mask]
    links = db['links'][db['group'][mask]]
    _, matrix = dense_tables(keys)
    scores = {k: np.full(len(pairs), np.nan) for k in ARMS}
    scores['frozen'] = db['sem'] + db['bm']
    metrics = {k: np.zeros(2) for k in scores}
    stats = []
    count = 0
    for block in ([1] if small else np.unique(folds)):
        probes, di = partition(keys, folds, links, block)
        ix = mask[folds == block]
        q = src[0][0][probes].astype(float)
        lexical = src[2][0][probes].astype(float)
        rng = np.random.default_rng(SEED + block)
        fit = np.ones(len(probes), bool)
        fit[rng.permutation(len(fit))[:len(fit) // 5]] = False
        perm = rng.permutation(fit.sum())
        count += len(di)
        moved = 0
        fitted = {k: [] for k in ARMS}
        for i in range(0, len(di), 32):
            ids = di[i:i + 32]
            d = docs[ids].astype(float)
            dense = matrix(probes, ids)
            bm = (lexical @ lex[ids].astype(float).T).toarray() * float(f['alpha'])
            s = (q @ d.T).toarray() + bm
            delta, sums, n = imprint(q, d, s, dense, fit, perm, rng)
            moved += n
            for k in ARMS:
                fitted[k].append(delta[k])
            for k in scores:
                metrics[k] += sums[k]
        index = np.searchsorted(di, pairs[ix, 1])
        test = np.column_stack([pairs[ix, 0], index])
        check(np.array_equal(di[index], pairs[ix, 1]), 'Wrong document')
        for k in ARMS:
            model = docs[di].astype(float)
            model.data += np.concatenate(fitted[k])
            check((model.data > 0.).all(), 'Empty atom')
            scores[k][ix] = match(src[0][0], model, test) + db['bm'][ix]
        stats.append([int(block), int(fit.sum()), len(di), moved])
        print(stats[-1])

    ix = db['dual']
    if small:
        ix = ix[db['block'][ix[:, 0]] == 1]
    g = db['group'][ix[:, 0]]
    m = {k: margins(v, ix) for k, v in scores.items()}
    base = polarity(m['frozen'])
    detail = {k: breakdown(polarity(v), base, g, db['links']) for k, v in m.items()}
    result = compare(m, g, db['links'], True)
    check(result['arms']['frozen']['wins'] == (98 if small else 3040), 'Reference drift')
    probes = {k: (v / count).tolist() for k, v in metrics.items()}
    print(probes)
    print({k: round(v['mean'] * 100, 4) for k, v in result['arms'].items()})
    return dict(dual=result, stats=stats, response=probes, detail=detail)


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.36 Bank distillation',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for name in ('dual', 'response'):
            for key, stats in report['dual']['arms'].items():
                value = stats['mean'] if name == 'dual' else report['response'][key][1]
                expected[name + '-' + key] = [value]
                task.get_logger().report_scalar(name, key, value, iteration=0)
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
