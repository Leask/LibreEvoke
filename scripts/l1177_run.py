"""Infer signed action support from both historical score interventions."""

import argparse
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l15_scale import verify_trace
from l19_context import SPEC
from l1120_crossfit import check_split
from l1153_run import load, source, transform
from l1176_lossmass import subsets, worst
from l1176_run import INPUTS as PRIOR
from l1177_atomcredit import EPS, FIELDS, analyze, identify

PREVIOUS = 'lossmass-v1176'
INPUTS = {**PRIOR, PREVIOUS: '7bd0b000ab479baac795301b13ee13ecbca8b03752fccf62820b8361b61195cc'}


def config():
    files = ['l1-177-atomcredit.md', 'l1177_atomcredit.py', 'l1177_run.py', 'test_l1177.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=SPEC['sha256'], metrics=list(FIELDS), eps=EPS)


def run(small):
    db, _, keys, q, d, _, frozen, _, z = source()
    _, scores = load(Path('../sloteffect-v1173'), 'data', 'fit')
    prev = json.loads((Path('..') / PREVIOUS / 'results/fit.json').read_text())['scores']['history']
    groups = subsets(db, small)
    groups.update({k + '_worst': worst(db, rows, scores) for k, rows in groups.items() if k.isdigit()})
    records, saved, stats = {}, {}, {}
    found = []
    for i in ([3] if small else range(5)):
        label = str(i)
        take = check_split(db, keys, [i])
        doc, lex = transform(d, z, frozen, label)
        cand, stats[label] = identify(q, doc, keys, take, lex, scores)
        print(label, stats[label], flush=True)
        found.append(cand)
    candidates = np.vstack(found)
    for k, rows in groups.items():
        rec = records[k] = analyze(keys, rows, scores, candidates, *d.shape, prev[k])
        saved[k] = np.array([rec[f] for f in FIELDS])
    focus = records['3_worst']
    barrier = focus['lost'] / 2.
    decision = 'shared' if focus['lower'] >= barrier else 'diffuse' if focus['upper'] < barrier else 'ambiguous'
    out = dict(history=records, stats=stats, decision=decision)
    if not small:
        check(receipt('smoke')['scores']['stats']['3'] == stats['3'], 'Identification drift')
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.177 Shared atom attribution',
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
