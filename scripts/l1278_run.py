"""Audit the signed loss ledger of two frozen query policies."""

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
from l1278_winledger import ARMS, FIELDS, evaluate, majority

PILOT = 32
PREVIOUS = Path('../rayfloor-v1277')
INPUTS = {
    'separate-v1211': '0b8f21d96c986b71e5b4f5b4ad9f59a91576bc23a6cb0bcb7383984cb6d93cc3',
    PREVIOUS.name: 'dd420df18bb6fadfa5b5dfc274e5dcb56996947414cfd6b149a456fcc4b07d51',
}


def config():
    files = ['l1-278-winledger.md', 'l1278_run.py', 'l1278_winledger.py', 'test_l1278.py']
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
    source = []
    for record in previous['history'].values():
        src, dst = record['source'], record['destination']
        archive = PREVIOUS / 'data' / (dst + '.npz')
        check(digest(archive) == previous['hashes'][dst], 'Model file')
        with np.load(archive, allow_pickle=False) as f:
            params = f['params']
            temp = record['paired_temp']
            for loc in (src, dst):
                role = 'local' if loc == src else 'learned'
                key = src + '_' + loc
                totals, groups, arrays = evaluate(rows[loc], bank, params, temp)
                history[str(len(history))] = dict(source=src, destination=loc, temp=temp,
                                                  learned=totals, groups=groups)
                if src == loc:
                    source.append(totals['joint'])
                for name in ARMS:
                    if loc == dst:
                        idx = 'step_' + name
                        check(np.array_equal(arrays[idx], f[idx][:len(arrays[idx])]), 'Action')
                    if not small:
                        for stat in ('wins', 'net'):
                            check(totals[name][stat] == record[role][name][stat], 'Rank')
                prefix[key] = {k: sha256(v[:PILOT * (2 if k.startswith('step_') else 1)].tobytes()).hexdigest()
                               for k, v in arrays.items()}
                if not small:
                    if src == loc:
                        check(abs(totals['joint']['drop'] - record['action']['drops'][1]) < 1.e-11, 'Loss')
                    path = DATA / (key + '.npz')
                    with path.open('xb') as stream:
                        np.savez(stream, **arrays)
                    hashes[key] = digest(path)
                print(key, totals['joint'], flush=True)
    if not small:
        check(prefix == receipt('smoke')['scores']['prefix'], 'Prefix')
    return dict(history=history, prefix=prefix, hashes=hashes, majority=majority(source))


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.278 Attainable loss', 'winledger', ARMS, FIELDS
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
