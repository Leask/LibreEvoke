"""Measure joint reach without fitting or selecting an action."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l1212_run import SOURCE
from l1216_run import data
from l1259_run import INPUTS as PRIOR
from l1260_decisionreach import ARMS, FIELDS, OPTIONS, PILOT, evaluate

PREVIOUS = Path('../marketcurve-v1259')
INPUTS = {
    SOURCE.name: PRIOR[SOURCE.name],
    PREVIOUS.name: '9e644c96291e3f3fac4c283209ba70646ae746f53205c4006f39c76ccbfec609',
}


def config():
    files = ['l1-260-decisionreach.md', 'l1260_run.py', 'l1260_decisionreach.py', 'test_l1260.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    return dict(inputs=INPUTS, files={k: digest(Path(__file__).with_name(k)) for k in files},
                arms=list(ARMS), options=list(OPTIONS), fields=list(FIELDS), pilot=PILOT)


def run(small):
    prior = json.loads((PREVIOUS / 'results/fit.json').read_text())['scores']
    probes = data(PILOT if small else None)[0]
    history, hashes, prefix = {}, {}, {}
    for ref in prior['history'].values():
        if ref['n'] != 2048:
            continue
        src, dst = ref['source'], ref['destination']
        key = f'{src}_{dst}_2048'
        item = probes[dst]
        path = PREVIOUS / 'data' / (key + '.npz')
        check(digest(path) == prior['hashes'][key], 'Actions')
        with np.load(path, allow_pickle=False) as f:
            actions = f['actions'][:len(item['qi'])]
        report, saved = evaluate(item, actions, None if small else ref['learned'])
        history[str(len(history))] = dict(key=key, learned=report)
        prefix[key] = {}
        for k, v in saved.items():
            n = PILOT * (2 if k in ('zero', 'moves', 'radius') else 1)
            prefix[key][k] = sha256(v[:n].tobytes()).hexdigest()
        print(key, report['context'], flush=True)
        if not small:
            check(prefix[key] == receipt('smoke')['scores']['prefix'][key], 'Prefix')
            fp = DATA / (key + '.npz')
            with fp.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[key] = digest(fp)
    check(len(history) == 4 and len(prefix) == 4, 'Coverage')
    rows = [v['learned']['context'] for v in history.values()]
    return dict(history=history, hashes=hashes, prefix=prefix,
                sign_insufficient=not small and all(2 * r['signed'] < r['grid'] for r in rows))


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.260 Fixed action reach', 'decisionreach', OPTIONS, FIELDS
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
