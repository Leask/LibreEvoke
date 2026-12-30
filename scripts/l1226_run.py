"""Replay locked source choices and score only the opposite TRAIN market."""

import argparse
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l1212_run import SOURCE, SHA
from l1216_companions import CHUNK, SEED
from l1216_run import data
from l1224_run import CHOICES, SIGNATURE
from l1226_queryfield import ARMS, FIELDS, PERM, decide, evaluate

OLD = Path('../netvote-v1224')
PARENT = '538f22e99dfd6cbb0f47f7453b1ce6148d1887b273a9f00ebff032907586039f'
PREV = Path('../votecohere-v1225')
REVIEW = 'e7d50eba4e036c2ff3f9b2ed2395f8447e4b9e741bffc92cd4a09083c7b3923e'


def config():
    files = ['l1-226-queryfield.md', 'l1226_queryfield.py', 'l1226_run.py', 'test_l1226.py']
    inputs = {SOURCE.name: SHA, OLD.name: PARENT, CHOICES.name: SIGNATURE, PREV.name: REVIEW}
    for name, h in inputs.items():
        check(digest(Path('..') / name / 'results/fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=inputs, chunk=CHUNK, seed=SEED, permutation=PERM,
                arms=list(ARMS), fields=list(FIELDS))


def run(small):
    evidence = json.loads((CHOICES / 'results/fit.json').read_text())['scores']
    check(evidence['direct']['net'], 'Insufficient supervision')
    ref = json.loads((OLD / 'results/fit.json').read_text())['scores']
    targets, _ = data(CHUNK if small else None)
    history, hashes = {}, {}
    for i, loc in enumerate(('es', 'jp')):
        dst = 'jp' if loc == 'es' else 'es'
        n = CHUNK if small else evidence['history'][loc]['n']
        path = CHOICES / 'data' / (loc + '.npz')
        check(digest(path) == evidence['hashes'][loc], 'Source decisions')
        with np.load(path, allow_pickle=False) as f:
            margin = f['margin'][:n]
        with np.load(SOURCE / 'data' / (loc + '.npz'), allow_pickle=False) as f:
            bank, w = f['qi'], f['qw'].astype(float)
        result, saved = evaluate(bank, w, targets[dst], margin)
        if not small:
            prior = ref['history'][str(i)]
            check(prior['source'] == loc and prior['destination'] == dst, 'Markets')
            path = OLD / 'data' / (loc + '.npz')
            check(digest(path) == ref['hashes'][loc], 'Previous scores')
            with np.load(path, allow_pickle=False) as old:
                check(np.array_equal(old['margin_base'], saved['margin_base']), 'Original margins')
                check(np.array_equal(abs(old['step_full']).sum(1), abs(saved['step_full']).sum(1)), 'Cost')
            path = DATA / (loc + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[loc] = digest(path)
        decide(result, None if small else prior)
        history[str(i)] = dict(source=loc, destination=dst, **result)
        print(loc, dst, result['scores']['full'], result['passed'], flush=True)
    return dict(history=history, hashes=hashes, passed=all(h['passed'] for h in history.values()))


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.226 Query direction field', 'queryfield', ARMS, FIELDS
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
