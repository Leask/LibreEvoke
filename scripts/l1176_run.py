"""Ordinary flips on the frozen historical panel."""

import argparse
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l15_scale import verify_trace
from l19_context import SPEC
from l1153_run import load, source
from l1175_run import INPUTS as PRIOR
from l1176_lossmass import FIELDS, analyze, subsets, worst

PREVIOUS = 'linkcredit-v1175'
INPUTS = {**PRIOR, PREVIOUS: 'f3eb38fddcfe2d13f739f055c7d926a9155843fade4b16b11f34336eeeb063fe'}


def config():
    files = ['l1-176-lossmass.md', 'l1176_lossmass.py', 'l1176_run.py', 'test_l1176.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=SPEC['sha256'], metrics=list(FIELDS))


def run(small):
    db, _, keys, *_ = source()
    _, scores = load(Path('../sloteffect-v1173'), 'data', 'fit')
    prev = json.loads((Path('..') / PREVIOUS / 'results/fit.json').read_text())['scores']['history']
    groups = subsets(db, small)
    groups.update({k + '_worst': worst(db, rows, scores) for k, rows in groups.items() if k.isdigit()})
    records, saved = {}, {}
    for k, rows in groups.items():
        rec = records[k] = analyze(keys, rows, scores)
        saved[k] = np.array([rec[f] for f in FIELDS])
        print(k, rec['net'], rec['lost'], rec['item']['top'], rec['query']['top'], flush=True)
    check(records['3_worst']['net'] == prev['all']['third']['biggest_loss'], 'Worst link')
    check(records['3']['net'] == prev['all']['third']['count'], 'Fold')
    out = dict(history=records)
    if not small:
        for k in ('all', 'outside'):
            check(records[k]['net'] == prev[k]['metrics']['ordinary']['count'], 'Prior scope')
        for k, v in receipt('smoke')['scores']['history'].items():
            check(v == records[k], 'Pilot drift')
        path = DATA / 'fit.npz'
        with path.open('xb') as stream:
            np.savez(stream, **saved)
        out['data'] = digest(path)
    return out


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
    bind(OUT / 'lock.json', setup)
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.176 Gross loss mass',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for scope, rec in report['history'].items():
            for f in FIELDS:
                value = rec[f]
                expected[scope + '-' + f] = [value]
                task.get_logger().report_scalar(scope, f, value, iteration=0)
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
