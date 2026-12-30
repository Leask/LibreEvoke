"""Document-shift feasibility on already observed scores, not an encoder."""

import argparse
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l15_scale import verify_trace
from l19_context import SPEC
from l1120_crossfit import check_split
from l1153_run import load, source
from l1166_run import INPUTS as PRIOR
from l1167_offsetgraph import EPS, FIELDS, LEVELS, analyze

PREVIOUS = 'localshift-v1166'
INPUTS = {**PRIOR, PREVIOUS: '1096a3b5d606da67f3e496a20e82314baf6bce483e98c7f417e889235f2eacfa'}


def config():
    files = ['l1-167-offsetgraph.md', 'l1167_offsetgraph.py', 'l1167_run.py', 'test_l1167.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=SPEC['sha256'], arms=list(LEVELS), eps=EPS)


def run(small):
    db, paired, keys, _, d, _, _, refs, _ = source()
    prior, archive = load(Path('..') / PREVIOUS, 'data', 'fit')
    scores = archive['live']
    check(np.array_equal(scores, refs['live']), 'Live replay')
    raw = dict(dual=db['dual'], agree=paired['agree'][0], ordinary=db['ordinary'])
    records, saved = {}, {}
    for i in ([1] if small else range(5)):
        label = str(i)
        take = check_split(db, keys, [i])
        tasks = {k: r[take[r[:, 0]]] for k, r in raw.items()}
        check(all(take[r].all() for r in tasks.values()), 'Crossed fold')
        r = records[label] = analyze(keys, scores, tasks, d.shape[0])
        old = prior['history'][label]['table']['dual']
        check(r['live'] == old['arms']['live'][0][0] and r['n'] == old['n'], 'History')
        saved[label] = np.asarray([[r['protection'][k][f] for f in FIELDS] for k in LEVELS])
        print(label, r['isolated'], r['gain'], flush=True)
    out = dict(history=records, gate={})
    for name in ('all', 'outside'):
        items = [v for k, v in records.items() if k != '0' or name == 'all']
        possible = sum(v['protection']['ordinary']['feasible'] for v in items)
        local = sum(v['isolated'] for v in items)
        out['gate'][name] = bool(2 * possible >= local and sum(v['targeted'] for v in items) > 0)
    if not small:
        check(receipt('smoke')['scores']['history']['1'] == records['1'], 'Pilot drift')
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.167 Common shift feasibility',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for label, record in report['history'].items():
            for name, t in record['protection'].items():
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
