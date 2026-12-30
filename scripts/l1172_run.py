"""Frozen choice attribution on historical FIT folds."""

import argparse
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l15_scale import verify_trace
from l19_context import SPEC
from l1120_crossfit import check_split
from l1153_run import load, source, transform
from l1171_run import INPUTS as PRIOR
from l1172_slotaxes import AXES, DRAWS, FIELDS, NAMES, SEED, replay, summarize, weights

PREVIOUS = 'slotchoice-v1171'
INPUTS = {**PRIOR, PREVIOUS: '18b5a137f8cfd784c07f4d788bcb5cc8fcfd7840f61a1403eb1cc9b5af702cb4'}


def config():
    files = ['l1-172-slotaxes.md', 'l1172_slotaxes.py', 'l1172_run.py', 'test_l1172.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=SPEC['sha256'], axes=list(AXES), seed=SEED, draws=DRAWS)


def run(small):
    db, _, keys, q, d, _, frozen, _, z = source()
    prior, scores = load(Path('..') / PREVIOUS, 'data', 'fit')
    rows = db['dual']
    group = db['group'][rows[:, 0]]
    block = db['block'][rows[:, 0]]
    masks = {'all': block >= 0, 'outside': block != 0}
    wt = np.hstack([weights(group, db['links'], m) for m in masks.values()])
    records, saved = {}, {}
    for i in ([1] if small else range(5)):
        label = str(i)
        take = check_split(db, keys, [i])
        doc, lex = transform(d, z, frozen, label)
        selected = block == i
        stats, data = replay(q, doc, keys, take, rows[selected], lex, prior['history'][label],
                             scores, i, wt[selected])
        records[label] = dict(stats=stats, checks=summarize(data))
        for k, v in data.items():
            saved[label + '_' + k] = v
        print(label, stats, data['chosen'][0], flush=True)
    total = {k: sum(saved[label + '_' + k] for label in records) for k in data}
    out = dict(history=records, summary=summarize(total))
    if not small:
        for j, scope in enumerate(('tables', 'outside')):
            ref = prior[scope]['dual']['arms']
            for h, idx in enumerate((0, 2)):
                observed = total['chosen'][2 * j + h, 1:3]
                expected = np.subtract(ref['choice'], ref['live'])[:, idx]
                check(np.allclose(observed, expected, rtol=0., atol=1.e-12), 'Prior ranks')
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.172 Slot-axis falsification',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for i, row in enumerate(report['summary']['actual']):
            name = ('all-' if i < 2 else 'outside-') + NAMES[i % 2]
            for key, value in zip(FIELDS, row):
                expected[name + '-' + key] = [value]
                task.get_logger().report_scalar(name, key, value, iteration=0)
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
