"""Fit slot priorities on only the other TRAIN market."""

import argparse
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l1212_run import SOURCE, SHA
from l1216_companions import CHUNK
from l1216_run import data
from l1226_queryfield import encode
from l1227_run import OLD, PARENT
from l1229_contrastmap import ARMS, FIELDS, GRID, SEED, evaluate

PREV = Path('../slotreach-v1228')
REVIEW = 'bacab4cb5443fa93c3bf85e23509cdf1a24da887e5963b22dc6b39d7c6e935f3'


def config():
    files = ['l1-229-contrastmap.md', 'l1229_contrastmap.py', 'l1229_run.py', 'test_l1229.py']
    inputs = {SOURCE.name: SHA, OLD.name: PARENT, PREV.name: REVIEW}
    for name, h in inputs.items():
        check(digest(Path('..') / name / 'results/fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=inputs, chunk=CHUNK, seed=SEED, grid=GRID, arms=list(ARMS), fields=list(FIELDS))


def budget(loc, target, ref):
    path = OLD / 'data' / (loc + '.npz')
    check(digest(path) == ref['hashes'][loc], 'Prior field')
    with np.load(SOURCE / 'data' / (loc + '.npz'), allow_pickle=False) as f:
        bank = f['qi']
    with np.load(path, allow_pickle=False) as f:
        model = {k[4:]: f[k] for k in f.files if k.startswith('fit_')}
        prior = f['step_full'][:len(target['qi'])]
    fresh = encode(model, bank, target['qi'], target['qw'].astype(float))[0]['full']
    check(np.array_equal(fresh, prior), 'Budget replay')
    return fresh


def run(small):
    check(json.loads((PREV / 'results/fit.json').read_text())['scores']['mode'] == 'landing', 'Gate')
    ref = json.loads((OLD / 'results/fit.json').read_text())['scores']
    rows, _ = data(CHUNK if small else None)
    history, hashes = {}, {}
    for i, record in ref['history'].items():
        loc, dst = record['source'], record['destination']
        check({loc, dst} == {'es', 'jp'}, 'Transfer')
        step = budget(loc, rows[dst], ref)
        result, saved = evaluate(rows[loc], rows[dst], step, None if small else record['scores'])
        if not small:
            path = DATA / (loc + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[loc] = digest(path)
        history[i] = dict(source=loc, destination=dst, **result)
        print(loc, dst, result['scores']['full'], result['passed'], flush=True)
    check({h['source'] for h in history.values()} == {'es', 'jp'}, 'Coverage')
    return dict(history=history, hashes=hashes, passed=all(h['passed'] for h in history.values()))


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.229 Slot contrast map', 'contrastmap', ARMS, FIELDS
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing run')
    if mode == 'smoke':
        bind(dest, dict(config=setup, scores=run(True)))
        return
    check(receipt('smoke')['config'] == setup, 'Smoke drift')
    check(run(True) == receipt('smoke')['scores'], 'Pilot drift')
    bind(OUT / 'lock.json', setup)
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name=name,
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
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
    main()
