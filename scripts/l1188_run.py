"""Measure protected incremental headroom on TRAIN complements."""

import argparse
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l15_scale import verify_trace
from l19_context import SPEC
from l1120_crossfit import check_split
from l1153_run import source, transform
from l168_run import states
from l1187_run import INPUTS as PRIOR
from l1169_slotbounds import BUDGET, training
from l1188_headroom import FIELDS, opportunities, retrace

PREVIOUS = 'bridge-v1187'
INPUTS = {**PRIOR, PREVIOUS: 'cb31ab0bf71720cf9e6fe595f965ac717dccc265d5820ee012cfd1c193c5c916'}


def config():
    files = ['l1-188-headroom.md', 'l1188_headroom.py', 'l1188_run.py', 'test_l1188.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=SPEC['sha256'], fields=list(FIELDS), budget=BUDGET)


def run(small):
    db, paired, keys, q, d, _, frozen, _, z = source()
    path = Path('../eligible-v1182/results/fit.json')
    state = states(d, np.unique(db['ids']), 'document')
    prior = json.loads(path.read_text())['scores']['history']
    links = db['links'][db['group']]
    records, saved = {}, {}
    for i in ([0] if small else range(5)):
        label = str(i)
        take = check_split(db, keys, [i])
        groups = training(db, paired, keys, take)
        doc, lex = transform(d, z, frozen, label)
        old, new, active, replay = retrace(db, paired, keys, q, doc, lex, take, state, i, prior[label])
        rows = groups['dual']
        w = (old[rows[:, ::2]] > old[rows[:, 1::2]]).all(1)
        check(w.sum() == prior[label]['train']['dual']['arms']['eligible'][0][0], 'Incumbent drift')
        r, positive, pred = opportunities(groups, keys[:, 1], links[rows[:, 0]], old, new, active)
        check(np.array_equal(replay(positive), pred, equal_nan=True), 'Action replay')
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.188 Residual headroom',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for label, record in report['history'].items():
            for key in FIELDS:
                value = record[key]
                expected.setdefault('headroom-' + key, []).append(value)
                task.get_logger().report_scalar('headroom', key, value, iteration=int(label))
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
