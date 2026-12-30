"""Joint protected posting moves on FIT training complements."""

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
from l1169_run import INPUTS as PRIOR
from l1169_slotbounds import BUDGET, EPS, training
from l1170_slotpack import ARMS, FIELDS, study

PREVIOUS = 'slotbounds-v1169'
INPUTS = {**PRIOR, PREVIOUS: 'a3f561a3dccf0f795fb413fd12217cc0526396ad0935fdd7860d5c223dc3e7b5'}


def config():
    files = ['l1-170-slotpack.md', 'l1170_slotpack.py', 'l1170_run.py', 'test_l1170.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=SPEC['sha256'], arms=list(ARMS), eps=EPS, budget=BUDGET)


def run(small):
    db, paired, keys, q, d, _, frozen, _, z = source()
    path = Path('..') / PREVIOUS / 'results/fit.json'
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
        r, arrays = study(q, doc, keys, scores, lex, tasks, take, links, prior[label])
        records[label] = r
        for k, v in arrays.items():
            saved[label + '_' + k] = v
        print(label, r['passed'], r['results']['fixed'], flush=True)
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.170 Joint posting certificates',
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
