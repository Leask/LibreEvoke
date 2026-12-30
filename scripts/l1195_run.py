"""Test the available protected corrections on historical FIT only."""

import argparse
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l15_scale import verify_trace
from l19_context import SPEC
from l1120_crossfit import check_split
from l1153_run import INPUTS as PRIOR, load, source, transform
from l1169_slotbounds import BUDGET, training
from l1195_lexgap import TYPES, FIELDS, study

PREVIOUS = 'eligible-v1182'
INPUTS = {
    **PRIOR,
    PREVIOUS: '2fc96db16067769914aaa169852a2820ebd8dc9cdbf38d1c830042658289dfe7',
    'crossratio-v1194': '5b2d9757df16a7c273f79afe39d4ecc54f9c93123b85222627409ec72fe00f7f',
}


def config():
    files = ['l1-195-lexgap.md', 'l1195_lexgap.py', 'l1195_run.py', 'test_l1195.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=SPEC['sha256'], fields=list(FIELDS), budget=BUDGET)


def run(small):
    db, paired, keys, q, d, _, frozen, _, z = source()
    prior, scores = load(Path('..') / PREVIOUS, 'data', 'fit')
    _, actions = load(Path('..') / PREVIOUS, 'actions', 'actions')
    base = scores['eligible']
    links = db['links'][db['group']]
    records, saved = {}, {}
    for i in ([1] if small else range(5)):
        label = str(i)
        use = check_split(db, keys, [i])
        doc, lex = transform(d, z, frozen, label)
        tasks = training(db, paired, keys, ~use)
        r = study(keys, q, doc, use, tasks, links, db['bm'], lex, base, actions[label + '_eligible'])
        ref = prior['history'][label]['tables']['dual']
        check(sum(t['rows'] for t in r.values()) == ref['n'], 'Incomplete partition')
        for j, field in enumerate(('w', 'p')):
            check(sum(t[field] for t in r.values()) == ref['arms']['eligible'][j][0], 'Ranking drift')
        records[label] = r
        saved[label] = np.array([[r[name][k] for k in FIELDS] for name in TYPES])
        print(label, r['both_zero'], flush=True)
    out = dict(history=records)
    if not small:
        check(receipt('smoke')['scores']['history']['1'] == records['1'], 'Pilot drift')
        for scope, first in [('all', 0), ('outside', 1)]:
            table = sum(saved[str(i)] for i in range(first, 5))
            out[scope] = {k: dict(zip(FIELDS, map(int, v), strict=True)) for k, v in zip(TYPES, table)}
        row = out['outside']['both_zero']
        out['gate'] = row['gain_links'] >= 10 and row['net'] > 0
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.195 Lexical ambiguity reach',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for label, record in report['history'].items():
            for name in TYPES:
                for field in FIELDS:
                    key = name + '_' + field
                    value = record[name][field]
                    expected.setdefault('lexgap-' + key, []).append(value)
                    task.get_logger().report_scalar('lexgap', key, value, iteration=int(label))
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
