"""Train on one development market, then encode the other's queries."""

import argparse
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l1203_masscurve import LIMIT, RIDGE, STEPS
from l1212_run import SOURCE, SHA
from l1216_companions import ARMS, CHUNK, FIELDS, SEED, experiment

PRIOR = Path('../localvote-v1215')
PARENT = '97fd5761e2b11308f99a62f28d5ca141210dd7339610175a20dfc0772fc5ebe8'


def config():
    files = ['l1-216-companions.md', 'l1216_companions.py', 'l1216_run.py', 'test_l1216.py']
    check(digest(SOURCE / 'results/fit.json') == SHA, 'Input')
    check(digest(PRIOR / 'results/fit.json') == PARENT, 'Prior')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs={SOURCE.name: SHA, PRIOR.name: PARENT}, chunk=CHUNK, seed=SEED,
                steps=STEPS, limit=LIMIT, ridge=RIDGE, mass=.025, fields=list(FIELDS))


def data(n):
    meta = json.loads((SOURCE / 'results/fit.json').read_text())['scores']
    rows = {}
    for loc in ('es', 'jp'):
        path = SOURCE / 'data' / (loc + '.npz')
        check(digest(path) == meta['hashes'][loc], 'Source data')
        size = n or meta['history'][loc]['n']
        sizes = dict(qi=2, qw=2, di=10, dw=10, target=1, labels=2)
        with np.load(path, allow_pickle=False) as files:
            rows[loc] = {k: files[k][:factor * size] for k, factor in sizes.items()}
    return rows, meta


def run(small):
    rows, meta = data(CHUNK if small else None)
    history, hashes = {}, {}
    for i, loc in enumerate(('es', 'jp')):
        dst = 'jp' if loc == 'es' else 'es'
        info, saved = experiment(rows[loc], rows[dst])
        history[str(i)] = dict(source=loc, destination=dst, **info)
        print(loc, dst, info['scores'], flush=True)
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
    check(run(True) == receipt('smoke')['scores'], 'Pilot drift')
    bind(OUT / 'lock.json', setup)
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.216 Cross-market companions',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for label, record in report['history'].items():
            for name in ARMS:
                for field in FIELDS:
                    key = name + '_' + field
                    value = record['learned'][name][field]
                    expected.setdefault('companions-' + key, []).append(value)
                    task.get_logger().report_scalar('companions', key, value, iteration=int(label))
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
