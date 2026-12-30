"""Count distinct one-strict ordinal interactions before training."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import DATA, OUT, receipt
from l15_scale import verify_trace
from l19_context import SPEC
from l115_run import inputs
from l123_run import prepare
from l164_run import panel
from l175_ordinal import ordinal
from l1120_crossfit import check_split
from l1190_run import INPUTS as PRIOR
from l1191_weakpairs import FIELDS, supply

PREVIOUS = 'polarityfit-v1190'
INPUTS = {**PRIOR, PREVIOUS: '1bea48fd50ce66ffb5c8c8a28aaf7ed6a0fe52ffa6a36bf861794ae57939ea53'}


def config():
    files = ['l1-191-weakpairs.md', 'l1191_weakpairs.py', 'l1191_run.py', 'test_l1191.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results' / 'fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, model=SPEC['sha256'], fields=list(FIELDS), min_rows=20, min_links=10)


def order_hash(rows):
    from hashlib import sha256

    return sha256(rows.astype('<i8').tobytes()).hexdigest()


def run(small):
    db = prepare()
    keys, _, _ = panel(db)
    with chdir('../exchange-v115'):
        _, _, raw, _, _ = inputs()
    grade = ordinal(keys, raw['rows'])
    records, saved = {}, {}
    for i in ([0] if small else range(5)):
        label = str(i)
        take = check_split(db, keys, [i])
        r, packed = supply(keys, raw['family'], db, np.where(take, -1, grade), take)
        r['order'] = order_hash(packed)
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.191 Weak contrast supply',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for label, record in report['history'].items():
            for key in FIELDS:
                value = record[key]
                expected.setdefault('weakpairs-' + key, []).append(value)
                task.get_logger().report_scalar('weakpairs', key, value, iteration=int(label))
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
