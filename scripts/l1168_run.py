"""Contract the historical score graph without exporting offsets."""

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
from l1167_run import INPUTS as PRIOR
from l1168_tiegraph import ARMS, DRAWS, FIELDS, SEED, pool, study

PREVIOUS = 'offsetgraph-v1167'
INPUTS = {**PRIOR, PREVIOUS: '65c769dfe2a43d182ae37d9c93d3dca75398c6ab1942e26e29951273e234a16b'}


def config():
    files = ['l1-168-tiegraph.md', 'l1168_tiegraph.py', 'l1168_run.py', 'test_l1168.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=SPEC['sha256'], arms=list(ARMS), seed=SEED, draws=DRAWS)


def run(small):
    db, paired, keys, _, d, _, frozen, refs, z = source()
    path = Path('..') / PREVIOUS / 'results/fit.json'
    prior = json.loads(path.read_text())['scores']['history']
    _, archive = load(Path('../localshift-v1166'), 'data', 'fit')
    scores = archive['live']
    check(np.array_equal(scores, refs['live']), 'Live replay')
    raw = dict(dual=db['dual'], agree=paired['agree'][0], ordinary=db['ordinary'])
    records, saved = {}, {}
    for i in ([1] if small else range(5)):
        label = str(i)
        take = check_split(db, keys, [i])
        tasks = {k: r[take[r[:, 0]]] for k, r in raw.items()}
        check(all(take[r].all() for r in tasks.values()), 'Crossed fold')
        doc, _ = transform(d, z, frozen, label)
        r = records[label] = study(doc, keys, scores, tasks, i, prior[label])
        saved[label] = np.asarray([r['results'][k]['draws'] for k in ARMS])
        print(label, r['possible'], [r['results'][k]['shared'] for k in ARMS], flush=True)
    out = dict(history=records, all=pool(records, False), outside=pool(records, True))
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.168 Identity contraction',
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
