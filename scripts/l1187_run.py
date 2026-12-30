"""Classify paired losses caused by substituting new slots."""

import argparse
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l15_scale import verify_trace
from l19_context import SPEC
from l1120_crossfit import check_split
from l1153_run import load, source
from l1186_run import INPUTS as PRIOR
from l1184_setchoice import NEW
from l1187_bridge import FIELDS, summarize

PREVIOUS = 'coupling-v1186'
INPUTS = {**PRIOR, PREVIOUS: 'c4b393fdede1b2fb71c6d187892fe65cc48ce277f0123740a5364419163a9af7'}


def config():
    files = ['l1-187-bridge.md', 'l1187_bridge.py', 'l1187_run.py', 'test_l1187.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=SPEC['sha256'], arms=list(NEW))


def run(small):
    db, _, keys, *_ = source()
    _, scores = load(Path('../setchoice-v1184'), 'data', 'fit')
    prev = json.loads(Path('../coupling-v1186/results/fit.json').read_text())['scores']['history']
    rows = db['dual']
    groups = db['links'][db['group'][rows[:, 0]]]
    records, saved = {}, {}
    cases = {'4': [4]} if small else {str(i): [i] for i in range(5)}
    if not small:
        cases.update(all=list(range(5)), outside=[0, 1, 2, 3], middle=[1, 2, 3])
    for label, folds in cases.items():
        take = np.logical_or.reduce([check_split(db, keys, [i]) for i in folds])
        mask = take[rows[:, 0]]
        check(take[rows[mask]].all(), 'Mixed subset')
        rec = summarize(rows[mask], keys, scores, groups[mask])
        total = sum(np.array(prev[str(i)]['series']) for i in folds)
        for j, name in enumerate(NEW):
            r = rec['arms'][name]
            for idx, key in [(0, 'eligible'), (1 + j, name)]:
                check(np.array_equal(r[key], total[idx, 0, ::2]), 'Legacy interaction')
            saved[label + '_' + name] = np.array([r[f] for f in FIELDS])
        records[label] = rec
        print(label, rec['shared'], rec['shared_protected'], rec['gate'], flush=True)
    out = dict(history=records)
    if not small:
        check(receipt('smoke')['scores']['history']['4'] == records['4'], 'Pilot drift')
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.187 Replacement bridge',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for scope, rec in report['history'].items():
            for name, values in rec['arms'].items():
                group = scope + '-' + name
                for f in FIELDS:
                    value = values[f]
                    expected[group + '-' + f] = [value]
                    task.get_logger().report_scalar(group, f, value, iteration=0)
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
