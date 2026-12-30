"""Measure additional lexical evidence, not a same-cost student."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import OUT, receipt
from l115_run import inputs
from l123_bias import balance
from l123_run import compare, margins, prepare, universe
from l125_interval import bounds, select
from l129_fields import LIMIT, SEED, gather

PARENT = '7e13bad88a05330b117ad996f6bf17ca0682219f3fe7b37a1cf0d0462ee84365'
NAMES = ['attributes', 'prose', 'learned', 'permuted']


def config():
    files = ['l1-29-fields.md', 'l129_fields.py', 'l129_run.py', 'test_l129.py']
    check(digest(Path('../attribution-v128/results/audit.json')) == PARENT, 'Parent drift')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, seed=SEED, limit=LIMIT)


def opportunity(start, delta, group):
    lo, hi = bounds(start, start + 4. * delta)
    saved = (hi > lo) & ~(start > 0.).all(1)
    return dict(affected=int((delta != 0.).any(1).sum()), saved=int(saved.sum()),
                potential=float(balance(group) @ saved))


def run(small):
    db = prepare()
    with chdir('../exchange-v115'):
        src, fit, raw, _, lex = inputs()
    edge = raw['edges'].astype(int)
    pairs, _, _ = universe(raw['rows'], edge)
    check(np.array_equal(pairs[:, 1], db['ids']), 'Ordering')
    block = db['block']
    take = block == 1 if small else np.ones(len(pairs), bool)
    field = np.zeros((len(pairs), 4))
    field[take], stats = gather(pairs[take], block[take], edge, src[2][0], lex, float(fit['alpha']))
    print('evidence', stats)
    base = db['sem'] + db['bm']
    scores = dict(frozen=base)
    params = {}
    for name, extra in zip(NAMES, field.T, strict=True):
        parts = []
        for key in ('dual', 'ordinary'):
            ix = db[key]
            ix = ix[take[ix[:, 0]]]
            g, f = db['group'][ix[:, 0]], block[ix[:, 0]]
            initial, step = margins(base, ix), margins(extra, ix)
            parts.append((initial, initial + 4. * step, initial, g, f))
            if key == 'dual':
                params[name] = opportunity(initial, step, g)
        scores['fixed_' + name] = base + extra
        if not small:
            mult = np.zeros(len(base))
            weights = []
            for k in range(5):
                panels = [[x[b != k] for x in xs] for *xs, b in parts]
                u, gain = select(panels, 0.)
                mult[block == k] = 4. * u
                weights.append(4. * u)
            scores[name] = base + mult * extra
            params[name]['mult'] = weights
    print('scope', params)
    report = {}
    for key in ('dual', 'ordinary'):
        ix = db[key]
        ix = ix[take[ix[:, 0]]]
        groups = db['group'][ix[:, 0]]
        report[key] = compare({k: margins(v, ix) for k, v in scores.items()}, groups,
                              db['links'], key == 'dual')
        arms = report[key]['arms']
        print(key, len(groups), {k: round(v['mean'] * 100, 4) for k, v in arms.items()})
        if not small:
            check(arms['frozen']['wins'] == (3040 if key == 'dual' else 320852), 'Baseline mismatch')
    return dict(report, params=params, stats=stats)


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
    pilot = receipt('smoke')['scores']['params']['learned']
    check(pilot['affected'] >= 5 and pilot['potential'] >= .01, 'Insufficient support')
    bind(OUT / 'lock.json', setup)
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.29 Absent title evidence',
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
