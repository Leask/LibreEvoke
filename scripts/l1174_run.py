"""Exact frozen-policy attribution on historical FIT folds."""

import argparse
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l15_scale import verify_trace
from l19_context import SPEC
from l1120_crossfit import check_split
from l1153_run import load, source
from l1172_slotaxes import weights
from l1173_run import INPUTS as PRIOR
from l1174_signcredit import ARMS, NAMES, SCOPES, reduce_rows, screen, visibility

PREVIOUS = 'sloteffect-v1173'
INPUTS = {**PRIOR, PREVIOUS: '70b4a28a62b78fe4265ccf5d912455ad8b9ef033e769b6b7c5a2f295b2cef7f0'}


def config():
    files = ['l1-174-signcredit.md', 'l1174_signcredit.py', 'l1174_run.py', 'test_l1174.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=SPEC['sha256'], arms=list(ARMS))


def run(small):
    db, paired, keys, *_ = source()
    prior, scores = load(Path('..') / PREVIOUS, 'data', 'fit')
    tasks = (db['ordinary'], db['dual'], paired['agree'][0])
    records, saved = {}, {}
    for i in ([1] if small else range(5)):
        label = str(i)
        take = check_split(db, keys, [i])
        n, m = visibility(keys, take, scores)
        result = {k: [] for k in ARMS}
        for j, rows in enumerate(tasks):
            group = db['group'][rows[:, 0]]
            block = db['block'][rows[:, 0]]
            wt = np.hstack([weights(group, db['links'], v) for v in (block >= 0, block != 0)])
            selected = block == i
            check(take[rows[selected]].all(), 'Crossed holdout')
            data = reduce_rows(rows[selected], keys, scores, j == 1, wt[selected], n, m)
            for k in ARMS:
                result[k].append(data[k])
        arrays = {k: np.concatenate(parts, axis=2) for k, parts in result.items()}
        for k, v in arrays.items():
            saved[label + '_' + k] = v
        records[label] = dict(n=n, m=m, series={k: v.tolist() for k, v in arrays.items()})
        print(label, n, m, arrays['actual'][1, 0], flush=True)
    total = {k: sum(saved[label + '_' + k] for label in records) for k in ARMS}
    out = dict(history=records, summary={k: v.tolist() for k, v in total.items()}, gate=screen(total))
    if not small:
        for j, scope in enumerate(('tables', 'outside')):
            for index, name in enumerate(NAMES):
                task = 'dual' if name == 'net' else name
                ref = prior[scope][task]['arms']
                diff = np.subtract(ref['effect'], ref['live'])[int(name == 'net'), [0, 2]]
                check(np.allclose(diff, total['actual'][1, 2*j:2*j + 2, index],
                                  rtol=0., atol=1.e-12), 'Replay')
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.174 Exact sign and gate controls',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for name, matrix in report['summary'].items():
            for scope, row in zip(SCOPES, matrix[1]):
                for key, value in zip(NAMES, row):
                    tag = scope + '-' + key
                    expected[name + '-' + tag] = [value]
                    task.get_logger().report_scalar(name, tag, value, iteration=0)
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
