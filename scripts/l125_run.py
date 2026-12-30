"""Cross-fit a scale-free, one-coefficient intervention, historical FIT only."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import OUT, receipt
from l115_run import inputs
from l123_run import compare, margins, prepare, universe
from l125_interval import FLOOR, RADIUS, line, overlap, select

PARENT = '67635d8a45fdc5332e1bf31b68e02c898d7f0bc8efb3f4924910a64cc4ce32ec'
SEED = 12510


def config():
    files = ['l1-25-interval.md', 'l125_interval.py', 'l125_run.py', 'test_l125.py']
    check(digest(Path('../lexical-v124/results/gradient.json')) == PARENT, 'Parent drift')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                seed=SEED, radius=RADIUS, floor=FLOOR, parent=PARENT)


def train(db, use):
    with chdir('../exchange-v115'):
        src, f, raw, docs, lexical = inputs()
    pairs, _, _ = universe(raw['rows'], raw['edges'].astype(int))
    check(np.array_equal(db['ids'], pairs[:, 1]), 'Alignment drift')
    sem, bm = db['sem'], db['bm']
    frozen = sem + bm
    scores, params = dict(frozen=frozen), {}
    fold = db['block']

    def tune(name, start, end, default):
        rows = []
        for panel in ('dual', 'ordinary'):
            idx = db[panel]
            m = [margins(v, idx) for v in (start, end, frozen)]
            rows.append((*m, db['group'][idx[:, 0]], fold[idx[:, 0]]))
        steps = np.full(len(sem), default)
        params[name] = {}
        for k in use:
            panels = [[x[b != k] for x in xs] for *xs, b in rows]
            u, gain = select(panels, default)
            steps[fold == k] = u
            params[name][str(k)] = [u, gain]
        return steps

    q = src[0][0]
    hit = overlap(q, docs, pairs)
    for name, query, shuffle in [('learned', False, False), ('random_d', False, True),
                                 ('query', True, False), ('random_q', True, True)]:
        fn = line(q, docs, pairs, hit, query, shuffle, SEED + int(query))
        check(np.allclose(fn(0., True), sem, rtol=1.e-10, atol=1.e-12), 'Sparse dot drift')
        step = tune(name, frozen, fn(1., False) + bm, 0.)
        scores[name] = fn(step[hit[0]], True) + bm

    binary = lexical.copy()
    binary.data.fill(1.)
    qi, di = pairs.T
    product = src[2][0][qi].astype(float).multiply(binary[di].astype(float))
    presence = np.asarray(product.sum(axis=1)).ravel() * float(f['alpha'])
    u = tune('binary', frozen, sem + presence, 0.)
    scores['binary'] = sem + ((1. - u) * bm + u * presence)
    u = tune('fusion', sem, sem + 4. * bm, .25)
    scores['fusion'] = sem + 4. * u * bm
    for name, by in params.items():
        print(name, [round(v[0], 3) for v in by.values()])
    return scores, params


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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.25 Scale-free joint intervals',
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
