"""Measure strict accuracy and discounted gains of frozen query actions."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l1292_run import checked
from l1299_run import INPUTS as PRIOR, source
from l1305_marginflow import ARMS, FIELDS, PILOT, SEED, evaluate, replay

LAST = Path('../slotprice-v1304')
INPUTS = {**PRIOR, LAST.name: '0cc47640f66cd74e998808f055c9d98ef5877822c94bbc2c0092f3eb26dd1aa8'}


def config():
    files = ['l1-305-marginflow.md', 'l1305_run.py', 'l1305_marginflow.py', 'test_l1305.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    return dict(inputs=INPUTS, files={k: digest(Path(__file__).with_name(k)) for k in files},
                arms=list(ARMS), fields=list(FIELDS), pilot=PILOT, seed=SEED)


def run(small):
    prefix, history, hashes = {}, {}, {}
    for loc in ('es', 'jp'):
        rows, offsets = source(loc, small)
        n = len(rows['qi'])
        with checked(LAST, loc) as old:
            saved = replay(rows, offsets, old['steps'][:n], old['values'][:n])
        record = evaluate(saved)
        prefix[loc] = {k: sha256(v[:PILOT].tobytes()).hexdigest() for k, v in saved.items()}
        if not small:
            check(prefix[loc] == receipt('smoke')['scores']['prefix'][loc], 'Pilot')
            path = DATA / (loc + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[loc] = digest(path)
        history[str(len(history))] = dict(site=loc, **record)
        print(loc, record['info'], record['transfer'], flush=True)
    transfer = not small and all(r['transfer'] for r in history.values())
    return dict(history=history, prefix=prefix, hashes=hashes, transfer=transfer)


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.305 Margin flow', 'marginflow', ARMS, FIELDS
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing run')
    if mode == 'smoke':
        bind(dest, dict(config=setup, scores=run(True)))
        return
    check(receipt('smoke')['config'] == setup, 'Smoke drift')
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
