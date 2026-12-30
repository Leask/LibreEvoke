"""Exact Cartesian guarantees for alternative posting labels on TRAIN."""

import argparse
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l15_scale import verify_trace
from l19_context import SPEC
from l1120_crossfit import check_split
from l127_router import match
from l1153_run import source, transform
from l168_run import states
from l1182_run import INPUTS as PRIOR
from l1169_slotbounds import BUDGET, EPS, training
from l1183_substitute import FIELDS, audit

PREVIOUS = 'eligible-v1182'
INPUTS = {**PRIOR, PREVIOUS: '2fc96db16067769914aaa169852a2820ebd8dc9cdbf38d1c830042658289dfe7'}


def config():
    files = ['l1-183-substitute.md', 'l1183_substitute.py', 'l1183_run.py', 'test_l1183.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=SPEC['sha256'], fields=list(FIELDS), eps=EPS, budget=BUDGET)


def run(small):
    db, paired, keys, q, d, _, frozen, _, z = source()
    path = Path('../tokenreach-v1181/results/fit.json')
    token, owner, h = states(d, np.unique(db['ids']), 'document')
    del owner, h
    prior = json.loads(path.read_text())['scores']['history']
    links = db['links'][db['group']]
    records, saved = {}, {}
    for i in ([0] if small else range(5)):
        label = str(i)
        take = check_split(db, keys, [i])
        tasks = training(db, paired, keys, take)
        doc, lex = transform(d, z, frozen, label)
        scores = np.full(len(keys), np.nan)
        scores[~take] = lex[~take] + match(q, doc, keys[~take])
        ref = prior[label]['results']['peak']
        r = audit(q, doc, keys, tasks, take, scores, lex, links, token, ref)
        records[label] = r
        saved[label] = np.array([r[k] for k in FIELDS])
        print(label, r, flush=True)
    gate = all(r['passed'] for r in records.values())
    out = dict(history=records, gate=gate)
    if not small:
        check(receipt('smoke')['scores']['history']['0'] == records['0'], 'Pilot drift')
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.183 Protected substitute sets',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for label, record in report['history'].items():
            for key in FIELDS:
                value = record[key]
                expected.setdefault('sets-' + key, []).append(value)
                task.get_logger().report_scalar('sets', key, value, iteration=int(label))
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
