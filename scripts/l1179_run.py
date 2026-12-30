"""Screen rejection-only policies by attainable W and P, not post hoc gates."""

import argparse
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l15_scale import verify_trace
from l19_context import SPEC
from l1120_crossfit import check_split
from l1153_run import load, source, transform
from l127_router import match
from l1178_run import INPUTS as PRIOR
from l1177_atomcredit import identify
from l1179_witness import FIELDS, LEVELS, audit, diagnose, witnesses

PREVIOUS = 'atomcenter-v1178'
INPUTS = {**PRIOR, PREVIOUS: 'ecd41c78059f04204b11931dc6fd5816cd76e3b214249fc17eb056037d9c7782'}


def config():
    files = ['l1-179-witness.md', 'l1179_witness.py', 'l1179_run.py', 'test_l1179.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=SPEC['sha256'], metrics=list(FIELDS), levels=list(LEVELS))


def run(small):
    db, _, keys, q, d, _, frozen, _, z = source()
    prior, scores = load(Path('..') / PREVIOUS, 'data', 'fit')
    links = db['links'][db['group']]
    rows = db['dual']
    records = {}
    saved = {k: np.full((len(rows), 2), -2, int) for k in LEVELS}
    for i in ([1] if small else range(5)):
        label = str(i)
        take = check_split(db, keys, [i])
        doc, lex = transform(d, z, frozen, label)
        base = match(q, doc, keys) + lex
        train = rows[~take[rows[:, 0]]]
        support = witnesses(q, doc, keys, take, base, train, links)
        cand, stats = identify(q, doc, keys, take, lex, scores)
        check(stats['ambiguous'] == 0, 'Unresolved action')
        rec, best = diagnose(db, keys, scores, take, cand, support, d.shape[0])
        rec['support'] = [int((support >= j).sum()) for j in (1, 2)]
        for k in LEVELS:
            saved[k][take[rows[:, 0]]] = best[k]
        records[label] = rec
        print(label, rec['support'], rec['two'], flush=True)
    out = dict(history=records)
    if not small:
        check(receipt('smoke')['scores']['history']['1'] == records['1'], 'Pilot drift')
        check(all((v >= -1).all() for v in saved.values()), 'Missing fold')
        out['audit'] = tables = audit(db, prior, saved)
        out['possible'] = {k: all(x['gate'][k] for x in tables.values()) for k in LEVELS}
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.179 Signed-class support bound',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for label, rec in report['history'].items():
            for k in LEVELS:
                name = label + '-' + k
                for f in FIELDS:
                    value = rec[k][f]
                    expected[name + '-' + f] = [value]
                    task.get_logger().report_scalar(name, f, value, iteration=0)
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
