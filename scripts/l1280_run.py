"""Audit the order path between two frozen single-task heads."""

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
from l1280_orderpath import ARMS, FIELDS, run_site

PILOT = 32
PREVIOUS = Path('../jointfloor-v1276')
INPUTS = {
    'separate-v1211': '0b8f21d96c986b71e5b4f5b4ad9f59a91576bc23a6cb0bcb7383984cb6d93cc3',
    'oddmask-v1279': '0db3b086b28be4c8faa674cdd9c2b180eb4fd6fe40e09f348898d642fdd9a4d7',
    PREVIOUS.name: '2d8d332f730c4f6ee29b8826557d244f3528c1c299d9be81a8d96656c99792ce',
}


def config():
    files = ['l1-280-orderpath.md', 'l1280_run.py', 'l1280_orderpath.py', 'test_l1280.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    check(not json.loads((PREVIOUS / 'results/fit.json').read_text())['scores']['passed'], 'Previous screen')
    check(digest(MODEL) == SPEC['sha256'], 'Model')
    return dict(inputs=INPUTS, head=SPEC['sha256'], files={k: digest(Path(__file__).with_name(k)) for k in files},
                arms=list(ARMS), fields=list(FIELDS), pilot=PILOT)


def run(small):
    rows = data(PILOT if small else None)[0]
    previous = json.loads((PREVIOUS / 'results/fit.json').read_text())['scores']
    history, hashes, prefix = {}, {}, {}
    bank = head()[0]
    for idx, record in previous['history'].items():
        src, dst = record['source'], record['destination']
        archive = PREVIOUS / 'data' / (dst + '.npz')
        check(digest(archive) == previous['hashes'][dst], 'Model file')
        with np.load(archive, allow_pickle=False) as f:
            params = f['params']
        info, arrays = run_site(rows[src], bank, params)
        history[idx] = dict(source=src, **info)
        prefix[src] = {}
        for name, array in arrays.items():
            part = array[array[:, 0] < PILOT] if name == 'events' else array[:2 * PILOT]
            prefix[src][name] = sha256(part.tobytes()).hexdigest()
        if not small:
            for name in ARMS[:4]:
                for field in FIELDS:
                    check(info['learned'][name][field] == record['local'][name][field], 'Prior totals')
            path = DATA / (src + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **arrays)
            hashes[src] = digest(path)
        print(src, info, flush=True)
    if not small:
        check(prefix == receipt('smoke')['scores']['prefix'], 'Prefix')
    both = all(x['strict']['stable'] for x in history.values())
    return dict(history=history, prefix=prefix, hashes=hashes, inspect_lists=both)


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.280 Order frontier', 'orderpath', ARMS, FIELDS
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
