"""Replay protected action capacity under same-token competition."""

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
from l1153_run import load, source, transform
from l168_run import states
from l1180_run import INPUTS as PRIOR
from l1169_slotbounds import BUDGET, EPS, training
from l1180_actionvalue import NEW
from l1181_tokenreach import ARMS, FIELDS, decision, masks, protected, replay

PREVIOUS = 'actionvalue-v1180'
INPUTS = {**PRIOR, PREVIOUS: 'a6d0184bc0f3c4e56da21e884216e5d9574edf52b2f0cf2cbcfc1f2068c3b92a'}


def config():
    files = ['l1-181-tokenreach.md', 'l1181_tokenreach.py', 'l1181_run.py', 'test_l1181.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=SPEC['sha256'], arms=list(ARMS), eps=EPS, budget=BUDGET)


def run(small):
    db, paired, keys, q, d, _, frozen, _, z = source()
    path = Path('../slotpack-v1170/results/fit.json')
    _, actions = load(Path('..') / PREVIOUS, 'actions', 'actions')
    _, oof = load(Path('..') / PREVIOUS, 'data', 'fit')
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
        train = np.unique(keys[~take, 0])
        exposure = np.asarray(q[train].astype(float).mean(0)).ravel()
        flags = masks(doc, token, exposure)
        r = protected(q, doc, keys, tasks, take, scores, lex, links, flags)
        check(r['all'] == prior[label]['results']['fixed'], 'Original packing')
        rows = db['dual']
        target = rows[take[rows[:, 0]]]
        check(take[target].all(), 'Mixed scope')
        held = {}
        for name in ('effect', *NEW):
            signed = actions[label + '_' + name]
            held[name] = replay(q, doc, keys, take, lex, target, flags['peak'], signed, oof, name)
        for k in ARMS:
            saved[label + '_' + k] = np.array([r[k][v] for v in FIELDS])
        records[label] = dict(results=r, held=held)
        print(label, [r[k]['isolated'] for k in ARMS], held['joint_value'], flush=True)
    out = dict(history=records)
    if not small:
        out['decision'] = decision(records)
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.181 Token nomination reach',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for label, record in report['history'].items():
            for name, t in record['results'].items():
                for key in FIELDS:
                    value = t[key]
                    expected.setdefault(name + '-' + key, []).append(value)
                    task.get_logger().report_scalar(name, key, value, iteration=int(label))
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
