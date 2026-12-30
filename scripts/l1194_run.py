"""Measure a frozen native relation on the L1.193 DEV roster."""

import argparse
from contextlib import chdir
import json
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l15_scale import verify_trace
from l19_context import SPEC
from l122_features import extract, labels, load, metadata, units
from l1191_run import order_hash
from l1193_devweak import choose, observe
from l1193_run import INPUTS as PRIOR, PANELS, SOURCE, remaining
from l1194_crossratio import DRAWS, FIELDS, SEED, evaluate, orient, restrict

PREVIOUS = 'devweak-v1193'
INPUTS = {**PRIOR, PREVIOUS: '54eac146bcfc22a52ce37ac29aa5aa14f503a0f4db0a813514c007d9b1f13657'}


def config():
    files = ['l1-194-crossratio.md', 'l1194_crossratio.py', 'l1194_run.py', 'test_l1194.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    for name, h in PANELS.items():
        check(digest(SOURCE / 'results' / (name + '.json')) == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, panels=PANELS, model=SPEC['sha256'], fields=list(FIELDS),
                draws=DRAWS, seed=SEED)


def run(small):
    torch.set_num_threads(1)
    prior = json.loads((Path('..') / PREVIOUS / 'results' / 'fit.json').read_text())['scores']
    check(prior['gate'], 'Supply')
    records, saved = {}, {}
    for i in range(1 if small else 2):
        key = str(i)
        ref = prior['history'][key]
        with chdir(SOURCE):
            pilot = units('pilot')
            seen = labels('pilot', 'b')
            items, grade = remaining(pilot, seen) if i else (pilot, seen)
            stats, roster = choose(grade)
            check(order_hash(roster) == ref['order'] and stats['selected'] == ref['selected'], 'Roster')
            if i:
                selected, roster = restrict(items, roster)
                data = extract(*metadata(selected))
            else:
                data = load('pilot')
        scores = np.einsum('ij,ikj->ik', data['q'], data['x'][:, :8], dtype=float)
        if not i:
            check(ref['votes'] == observe(scores, roster), 'Pilot comparison drift')
        semantic = orient(scores, roster)
        lexical = orient(data['lex'], roster)
        first = roster[:, 0] % 2 == 0
        check(first.sum() == ref['strict_first'], 'Orientation')
        records[key] = evaluate(semantic, lexical, first)
        saved[key] = np.column_stack((semantic, lexical, first))
        print(key, records[key], flush=True)
    out = dict(history=records)
    if not small:
        check(receipt('smoke')['scores']['history']['0'] == records['0'], 'Pilot drift')
        out['gate'] = records['1']['passed']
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.194 Native DEV contrasts',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for label, record in report['history'].items():
            for key in FIELDS:
                value = record[key]
                expected.setdefault('crossratio-' + key, []).append(value)
                task.get_logger().report_scalar('crossratio', key, value, iteration=int(label))
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
