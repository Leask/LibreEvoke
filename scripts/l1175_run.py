"""Sensitivity of paired diagnostic gains on historical FIT."""

import argparse
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l15_scale import verify_trace
from l19_context import SPEC
from l1153_run import load, source
from l1174_run import INPUTS as PRIOR
from l1175_linkcredit import FIELDS, METRICS, analyze

PREVIOUS = 'signcredit-v1174'
INPUTS = {**PRIOR, PREVIOUS: 'b6b89b2d5011e45cc61d6a0110214382f4e1b638cf4bca2b3c69dd5358b137fd'}


def config():
    files = ['l1-175-linkcredit.md', 'l1175_linkcredit.py', 'l1175_run.py', 'test_l1175.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=SPEC['sha256'], metrics=list(METRICS))


def run(small):
    db, _, keys, *_ = source()
    _, scores = load(Path('../sloteffect-v1173'), 'data', 'fit')
    prev = json.loads((Path('..') / PREVIOUS / 'results/fit.json').read_text())['scores']
    records, saved = {}, {}
    for label in (['outside'] if small else ['outside', 'all']):
        rec = records[label] = analyze(db, keys, scores, prev, label == 'outside')
        saved[label] = np.array([[rec['metrics'][k][f] for f in FIELDS] for k in METRICS])
        print(label, rec['detail'], rec['robust'], flush=True)
    out = dict(history=records, passed=all(v['robust'] for v in records.values()))
    if not small:
        check(receipt('smoke')['scores']['history']['outside'] == records['outside'], 'Pilot drift')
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.175 Joint interaction deletion',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for scope, rec in report['history'].items():
            for key, stats in rec['metrics'].items():
                for f in FIELDS:
                    value = stats[f]
                    tag = scope + '-' + key
                    expected[tag + '-' + f] = [value]
                    task.get_logger().report_scalar(tag, f, value, iteration=0)
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
