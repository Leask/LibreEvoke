"""Estimate blend ratios without using target products for fitting."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l1246_run import LISTS, INPUTS as PRIOR, subset
from l1266_crossblend import ARMS, CHANNELS, FIELDS, PILOT, evaluate

MIX = Path('../lexreplay-v1264')
LIMIT = Path('../blendbound-v1265')
INPUTS = {
    LISTS.name: PRIOR[LISTS.name],
    LIMIT.name: 'c1cfc41ccef2b7a2fcf5a0cc25662217e6402e6ab35eef1b940dfaa800287806',
    MIX.name: '1243bafb9ce57c08c8d8170ab793f11e6cf121292d7ec41bc9fe4b636ab0afa5',
}


def config():
    files = ['l1-266-crossblend.md', 'l1266_run.py', 'l1266_crossblend.py', 'test_l1266.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    return dict(inputs=INPUTS, files={k: digest(Path(__file__).with_name(k)) for k in files},
                channels=list(CHANNELS),
                arms=list(ARMS), fields=list(FIELDS), pilot=PILOT)


def run(small):
    prior = json.loads((LISTS / 'results/fit.json').read_text())['scores']
    mixed = json.loads((MIX / 'results/fit.json').read_text())['scores']
    bounds = json.loads((LIMIT / 'results/fit.json').read_text())['scores']
    history, hashes, prefix = {}, {}, {}
    for index, loc in enumerate(('es', 'jp')):
        path = LISTS / 'data' / (loc + '.npz')
        check(digest(path) == prior['hashes'][loc], 'Codes')
        with np.load(path, allow_pickle=False) as f:
            check(len(f['length']) == 2048, 'Lists')
            full = subset(f, 2048)
            data = subset(f, PILOT) if small else full
        n = len(data['length'])
        path = MIX / 'data' / (loc + '.npz')
        check(digest(path) == mixed['hashes'][loc], 'Lexical inputs')
        with np.load(path, allow_pickle=False) as f:
            lex = f['lex'][:len(data['grade'])]
            scale = f['scale']
            previous = f['values'][:n]
        path = LIMIT / 'data' / (loc + '.npz')
        check(digest(path) == bounds['hashes'][loc], 'Ceilings')
        with np.load(path, allow_pickle=False) as f:
            record, saved = evaluate(data, lex, scale, previous, f['oracle'][:n])
        history[str(index)] = dict(site=loc, **record)
        print(loc, record['pooled'], record['passed'], flush=True)
        prefix[loc] = {}
        for key in ('sem', 'supply', 'oracle'):
            m = int(data['length'][:PILOT].sum()) if key == 'sem' else PILOT
            prefix[loc][key] = sha256(saved[key][:m].tobytes()).hexdigest()
        if not small:
            check(prefix[loc] == receipt('smoke')['scores']['prefix'][loc], 'Pilot')
            fp = DATA / (loc + '.npz')
            with fp.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[loc] = digest(fp)
    passed = not small and all(h['passed'] for h in history.values())
    return dict(history=history, hashes=hashes, prefix=prefix, passed=passed)


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.266 Cross-product fusion', 'crossblend', ARMS, FIELDS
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
