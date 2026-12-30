"""Run frozen-market student comparisons with offline traces."""

import argparse
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l1203_masscurve import LIMIT, RIDGE, STEPS
from l1212_run import SOURCE, SHA
from l1216_companions import CHUNK, FIELDS, SEED
from l1216_run import data
from l1217_oddpair import ARMS, OLD, compare

REFERENCE = Path('../companions-v1216')
PARENT = '2689498afef2b85f890cb2d9f1caeaae392c1d364457083fe67377f057d7ca42'


def config():
    files = ['l1-217-oddpair.md', 'l1217_oddpair.py', 'l1217_run.py', 'test_l1217.py']
    check(digest(SOURCE / 'results/fit.json') == SHA, 'Input')
    check(digest(REFERENCE / 'results/fit.json') == PARENT, 'Prior')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs={SOURCE.name: SHA, REFERENCE.name: PARENT}, chunk=CHUNK, seed=SEED,
                steps=STEPS, limit=LIMIT, ridge=RIDGE, mass=.025, fields=list(FIELDS))


def replay(loc, info, saved, small):
    path = REFERENCE / 'results' / ('smoke.json' if small else 'fit.json')
    ref = json.loads(path.read_text())['scores']
    label = '0' if loc == 'es' else '1'
    for k, base in OLD.items():
        check(info['scores'][k] == ref['history'][label]['scores'][base], 'Control counts')
    if small:
        return
    path = REFERENCE / 'data' / (loc + '.npz')
    check(digest(path) == ref['hashes'][loc], 'Frozen scores')
    with np.load(path, allow_pickle=False) as earlier:
        for k, base in OLD.items():
            for field in ('design_', 'step_', 'margin_'):
                check(np.array_equal(saved[field + k], earlier[field + base]), 'Replay')


def run(small, experiment, validate):
    rows, meta = data(CHUNK if small else None)
    history, hashes = {}, {}
    for i, loc in enumerate(('es', 'jp')):
        dst = 'jp' if loc == 'es' else 'es'
        info, saved = experiment(rows[loc], rows[dst])
        validate(loc, info, saved, small)
        history[str(i)] = dict(source=loc, destination=dst, **info)
        print(loc, dst, info['scores']['full'], info['passed'], flush=True)
        if not small:
            ref = meta['history'][dst]
            base = info['scores']['base']
            check([base['wins'], base['net']] == ref['scores']['base'][:2], 'Ranking')
            check(base['private'] == ref['own']['base'], 'Private')
            path = DATA / (loc + '.npz')
            with path.open('xb') as f:
                np.savez(f, **saved)
            hashes[loc] = digest(path)
    return dict(history=history, hashes=hashes, passed=all(h['passed'] for h in history.values()))


def execute(setup, experiment, validate, name, series, arms, fields=FIELDS):
    from clearml import Task

    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing run')
    if mode == 'smoke':
        bind(dest, dict(config=setup, scores=run(True, experiment, validate)))
        return
    check(receipt('smoke')['config'] == setup, 'Smoke drift')
    check(run(True, experiment, validate) == receipt('smoke')['scores'], 'Pilot drift')
    bind(OUT / 'lock.json', setup)
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name=name,
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False, experiment, validate)
        for label, record in report['history'].items():
            for arm in arms:
                for field in fields:
                    key = arm + '_' + field
                    value = record['learned'][arm][field]
                    expected.setdefault(series + '-' + key, []).append(value)
                    task.get_logger().report_scalar(series, key, value, iteration=int(label))
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    execute(config(), compare, replay, 'L1.217 Reflected intercept', 'oddpair', ARMS)
