"""Measure conditional transport on the same sign-paired axes."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l1216_run import data
from l1239_run import MODEL, SPEC, head
from l1281_solidangle import CHUNK, COUNT
from l1283_pairedaxes import ARMS, FIELDS, geometry, replay

PILOT = 32
BASE = Path('../jointfloor-v1276')
BANKS = Path('../solidangle-v1281')
PREVIOUS = Path('../wincap-v1282')
INPUTS = {
    'separate-v1211': '0b8f21d96c986b71e5b4f5b4ad9f59a91576bc23a6cb0bcb7383984cb6d93cc3',
    BASE.name: '2d8d332f730c4f6ee29b8826557d244f3528c1c299d9be81a8d96656c99792ce',
    BANKS.name: '591f259d9fdefbc2913a9934e11ad3a62abfc0ee52ec44bfd85401d785d4a72b',
    PREVIOUS.name: '3b69520861d4762cc2e74bd1263dcd13e1cffd1161d47107b7070b90ff222463',
}


def config():
    files = ['l1-283-pairedaxes.md', 'l1283_run.py', 'l1283_pairedaxes.py', 'test_l1283.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    check(not json.loads((PREVIOUS / 'results/fit.json').read_text())['scores']['passed'], 'Previous screen')
    check(digest(MODEL) == SPEC['sha256'], 'Model')
    return dict(inputs=INPUTS, head=SPEC['sha256'], files={k: digest(Path(__file__).with_name(k)) for k in files},
                arms=list(ARMS), fields=list(FIELDS), pilot=PILOT, count=COUNT, chunk=CHUNK)


def run(small):
    rows = data(PILOT if small else None)[0]
    count = CHUNK if small else COUNT
    base = json.loads((BASE / 'results/fit.json').read_text())['scores']
    banks = json.loads((BANKS / 'results/fit.json').read_text())['scores']
    kind = 'smoke' if small else 'fit'
    previous = json.loads((PREVIOUS / 'results' / (kind + '.json')).read_text())['scores']
    history, hashes, prefix, host, controls = {}, {}, {}, {}, {}
    bank = head()[0]
    for idx, record in base['history'].items():
        src, dst = record['source'], record['destination']
        archive = BASE / 'data' / (dst + '.npz')
        check(digest(archive) == base['hashes'][dst], 'Model')
        with np.load(archive, allow_pickle=False) as f:
            host[src], controls[src] = geometry(rows[src], bank, f['params'])
        if not small:
            check(controls[src] == banks['history'][idx]['controls'], 'Local references')
    for idx, record in previous['history'].items():
        src, dst = record['source'], record['destination']
        archive = BANKS / 'data' / (src + '.npz')
        check(digest(archive) == banks['hashes'][src], 'Sphere')
        with np.load(archive, allow_pickle=False) as f:
            axes = f['axes'][:, 0, :count]
            states = f['sphere'][:, :count, :, :len(rows[src]['qi'])]
        info, out = replay(axes, states, host[dst], controls[src], controls[dst])
        sizes = [info['learned'][k]['chosen'] for k in ARMS]
        check(sizes == record['cap']['counts'], 'L1.282 membership')
        history[idx] = dict(source=src, destination=dst, **info)
        prefix[src] = sha256(out[:, :CHUNK, :, :2 * PILOT].tobytes()).hexdigest()
        if not small:
            path = DATA / (src + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, cross=out)
            hashes[src] = digest(path)
        print(src, info['learned'], flush=True)
    if not small:
        check(prefix == receipt('smoke')['scores']['prefix'], 'Prefix')
    both = all(x['passed'] for x in history.values())
    return dict(history=history, prefix=prefix, hashes=hashes, passed=not small and both)


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.283 Paired axes', 'pairedaxes', ARMS, FIELDS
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
