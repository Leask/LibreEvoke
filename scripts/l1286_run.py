"""Bound net wins using the archived paired recommendations."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import OUT, receipt
from l1281_solidangle import CHUNK, COUNT
from l1285_localchoice import ARMS as OLD
from l1286_signbound import ARMS, FIELDS, ORBIT, run_site

PILOT = 32
BANKS = Path('../solidangle-v1281')
PREVIOUS = Path('../localchoice-v1285')
INPUTS = {
    BANKS.name: '591f259d9fdefbc2913a9934e11ad3a62abfc0ee52ec44bfd85401d785d4a72b',
    PREVIOUS.name: '32d1405f0f8d4e4b2cc3dcb196f51c782c9fce18bf14252c0bc79c1a3c1e4c45',
}


def config():
    files = ['l1-286-signbound.md', 'l1286_run.py', 'l1286_signbound.py', 'test_l1286.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    check(not json.loads((PREVIOUS / 'results/fit.json').read_text())['scores']['passed'], 'Previous screen')
    return dict(inputs=INPUTS, files={k: digest(Path(__file__).with_name(k)) for k in files},
                arms=list(ARMS), fields=list(FIELDS), pilot=PILOT, count=COUNT, chunk=CHUNK,
                orbits=list(ORBIT))


def run(small):
    count = CHUNK if small else COUNT
    banks = json.loads((BANKS / 'results/fit.json').read_text())['scores']
    previous = json.loads((PREVIOUS / 'results/fit.json').read_text())['scores']
    kind = 'smoke' if small else 'fit'
    old = json.loads((PREVIOUS / 'results' / (kind + '.json')).read_text())['scores']
    history, prefix = {}, {}
    for idx, record in old['history'].items():
        src = record['source']
        path = PREVIOUS / 'data' / (src + '.npz')
        check(digest(path) == previous['hashes'][src], 'Choices')
        with np.load(path, allow_pickle=False) as f:
            base = f['base'][:2 * PILOT if small else None]
            signs = f['signs'][:, :count, :len(base)]
        path = BANKS / 'data' / (src + '.npz')
        check(digest(path) == banks['hashes'][src], 'States')
        with np.load(path, allow_pickle=False) as f:
            states = f['sphere'][:, :count, :, :len(base)]
        info = run_site(states, signs, base)
        for k, batch in zip(ARMS, record['batches'], strict=True):
            for name, row in info['tables'][k]['values'].items():
                if name in OLD:
                    check(row == batch['totals'][OLD.index(name)], 'Replay')
        prefix[src] = sha256(signs[:, :CHUNK, :2 * PILOT].tobytes()).hexdigest()
        history[idx] = dict(source=src, **info)
        print(src, info['learned'], flush=True)
    check(prefix == previous['prefix'], 'Prefix')
    return dict(history=history, prefix=prefix, room=not small and all(x['room'] for x in history.values()))


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.286 Two-sign envelope', 'signbound', ARMS, FIELDS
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
