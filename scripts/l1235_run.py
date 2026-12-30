"""Fit two source-only heads and test equal-direction assignment."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l1212_run import SOURCE, SHA
from l1216_companions import CHUNK
from l1216_run import data
from l1232_labeldelta import SEED
from l1232_run import BOUND, LIMIT
from l1233_selfgap import FIELDS
from l1235_splitfield import ARMS, DRAWS, evaluate

PREV = Path('../pairinputs-v1234')
REVIEW = 'ef778b6f16b0d97dae8d7ef788a057e7619487f95b6d6b54d9da2580b1f44dcf'


def config():
    files = ['l1-235-splitfield.md', 'l1235_splitfield.py', 'l1235_run.py', 'test_l1235.py']
    inputs = {SOURCE.name: SHA, PREV.name: REVIEW, LIMIT.name: BOUND}
    for name, h in inputs.items():
        check(digest(Path('..') / name / 'results/fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=inputs, chunk=CHUNK, draws=DRAWS, seed=SEED, arms=list(ARMS), fields=list(FIELDS))


def run(small):
    prior = json.loads((PREV / 'results/fit.json').read_text())['scores']
    check(not any(prior['direction'].values()), 'Prior')
    ref = json.loads((LIMIT / 'results/fit.json').read_text())['scores']
    sources, _ = data(None)
    targets = data(CHUNK)[0] if small else sources
    history, prefix, hashes = {}, {}, {}
    for i, name in enumerate(('es', 'jp')):
        src = 'jp' if name == 'es' else 'es'
        path = LIMIT / 'data' / (src + '.npz')
        check(digest(path) == ref['hashes'][src], 'Frozen priorities')
        with np.load(path, allow_pickle=False) as f:
            result, saved = evaluate(sources[src], targets[name], f['priority_full'])
        history[str(i)] = dict(source=src, destination=name, **result)
        prefix[name] = {k: sha256(v[:CHUNK].tobytes()).hexdigest() for k, v in saved.items()}
        print(name, result['gate'], flush=True)
        if not small:
            check(prefix[name] == receipt('smoke')['scores']['prefix'][name], 'Prefix drift')
            for k in ('raw', 'base'):
                check(result['learned'][k] == prior['history'][str(i)]['learned'][k], 'Prior score')
            path = DATA / (name + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[name] = digest(path)
    keys = ('ranking', 'fewer', 'retained', 'passed')
    direction = {k: all(h['gate'][k] for h in history.values()) for k in keys}
    return dict(history=history, hashes=hashes, prefix=prefix, direction=direction)


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.235 Equal head priorities', 'splitfield', ARMS, FIELDS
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
