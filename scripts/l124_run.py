"""L1.24: matched lexical fits; retain every historical comparison."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import OUT, receipt
from l115_run import inputs
from l123_run import compare, margins, prepare, universe
from l124_lexical import REG, TEMP, channels, dataset, fit

PARENT = 'b9b0dcdc2fd72c3327037f9a1d67f643a2fc4317aaa722318381c8838a27c843'
SEED = 12410
MODELS = dict(fusion=[1], presence=[2], learned=[1, 2], shuffled=[3, 2])


def config():
    files = ['l1-24-lexical.md', 'l124_lexical.py', 'l124_run.py', 'test_l124.py']
    check(digest(Path('../bias-v123/results/fit.json')) == PARENT, 'Parent drift')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                seed=SEED, regularizer=REG, temp=TEMP, parent=PARENT, models=MODELS)


def features(db):
    with chdir('../exchange-v115'):
        src, f, raw, _, lexical = inputs()
    pairs, _, _ = universe(raw['rows'], raw['edges'].astype(int))
    check(np.array_equal(db['ids'], pairs[:, 1]), 'Alignment drift')
    q = src[2][0]
    binary, shuffled = channels(lexical, np.random.default_rng(SEED))

    def score(matrix):
        result = []
        for i in range(0, len(pairs), 2048):
            qi, di = pairs[i:i + 2048].T
            x = q[qi].astype(float).multiply(matrix[di].astype(float))
            result.append(np.asarray(x.sum(axis=1)).ravel())
        return np.concatenate(result) * float(f['alpha'])

    check(np.array_equal(score(lexical), db['bm']), 'BM25 mismatch')
    return np.column_stack([db['sem'], db['bm'], score(binary), score(shuffled)])


def train(db, x, use):
    panels = []
    for name in ('dual', 'ordinary'):
        idx = db[name]
        m = np.stack([margins(v, idx) for v in x.T], axis=2)
        panels.append((m, db['group'][idx[:, 0]], db['block'][idx[:, 0]]))

    scores = dict(frozen=x[:, 0] + x[:, 1], binary=x[:, 0] + x[:, 2], semantic=x[:, 0])
    params = {}
    for i in use:
        params[str(i)] = {}
        held = db['block'] == i
        for name, columns in MODELS.items():
            data = [dataset(m[:, :, [0] + columns], group, block != i)
                    for m, group, block in panels]
            w = fit(data)
            params[str(i)][name] = w.tolist()
            pred = scores.setdefault(name, np.full(len(x), np.nan))
            pred[held] = x[held, 0] + x[held][:, columns] @ w
    return scores, params


def run(small):
    db = prepare()
    f = db['block']
    use = [1] if small else list(range(5))
    scores, params = train(db, features(db), use)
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.24 Lexical invariance',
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
