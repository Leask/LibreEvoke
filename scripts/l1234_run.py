"""Separate the final source row into question and product inputs."""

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
from l1233_selfgap import FIELDS, SIZE
from l1234_pairinputs import ARMS, evaluate

PREV = Path('../selfgap-v1233')
REVIEW = '221d766b4e6d936406d0973c9abb7a40f1bfd5e01964398e4af7e3cdc809e449'


def config():
    files = ['l1-234-pairinputs.md', 'l1234_pairinputs.py', 'l1234_run.py', 'test_l1234.py']
    inputs = {SOURCE.name: SHA, PREV.name: REVIEW}
    for name, h in inputs.items():
        check(digest(Path('..') / name / 'results/fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=inputs, chunk=CHUNK, size=SIZE, arms=list(ARMS), fields=list(FIELDS))


def run(small):
    prior = json.loads((PREV / 'results/fit.json').read_text())['scores']
    check(prior['direction']['inside'] and not prior['direction']['outside'], 'Prior')
    sources, _ = data(None)
    targets = data(CHUNK)[0] if small else sources
    check(SIZE + 1 == min(len(s['target']) for s in sources.values()), 'Count')
    history, prefix, hashes = {}, {}, {}
    for i, name in enumerate(('es', 'jp')):
        path = PREV / 'data' / (name + '.npz')
        check(digest(path) == prior['hashes'][name], 'Window')
        with np.load(path, allow_pickle=False) as f:
            result, saved = evaluate(sources[name], targets[name], f)
        history[str(i)] = dict(destination=name, **result)
        prefix[name] = {k: sha256(v[:CHUNK].tobytes()).hexdigest() for k, v in saved.items()}
        print(name, result['gate'], flush=True)
        if not small:
            check(prefix[name] == receipt('smoke')['scores']['prefix'][name], 'Prefix drift')
            ref = prior['history'][str(i)]['learned']
            for k in ('inside', 'outside', 'raw', 'base'):
                check(result['learned'][k] == ref[k], 'Prior score')
            path = DATA / (name + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[name] = digest(path)
    keys = ('products', 'partner', 'independent')
    direction = {k: all(h['gate'][k] for h in history.values()) for k in keys}
    return dict(history=history, hashes=hashes, prefix=prefix, direction=direction)


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.234 Final row inputs', 'pairinputs', ARMS, FIELDS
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
