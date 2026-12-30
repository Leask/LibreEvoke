"""Evaluate fixed-positive competitor contrasts across disjoint TRAIN families."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l1268_run import INPUTS as PRIOR, PILOT, TEACHER, inputs
from l1273_rivalmean import ARMS, FIELDS, evaluate

BASE = Path('../coordfit-v1268')
PREVIOUS = Path('../exactonly-v1272')
INPUTS = {
    **PRIOR,
    BASE.name: '4a127ee4d0aec8ae649d6022dd836dcd21eab97259c24c87c49ac14e3f8436bb',
    PREVIOUS.name: '6c25cdb093352734f74cd428371ed31c59fe75897743a4f3c279d493608d437f',
}


def config():
    files = ['l1-273-rivalmean.md', 'l1273_run.py', 'l1273_rivalmean.py', 'test_l1273.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    check(not json.loads((PREVIOUS / 'results/fit.json').read_text())['scores']['passed'], 'Previous screen')
    return dict(inputs=INPUTS, files={k: digest(Path(__file__).with_name(k)) for k in files},
                arms=list(ARMS), fields=list(FIELDS), pilot=PILOT)


def run(small):
    history, hashes, prefix = {}, {}, {}
    for index, loc in enumerate(('es', 'jp')):
        rows, _, mixture = inputs(loc, small)
        record, saved = evaluate(rows, mixture)
        with np.load(TEACHER / 'data' / (loc + '.npz'), allow_pickle=False) as f:
            r, s = saved['keys'][:, :2].T
            check(np.array_equal(f['steps'][r, s, 0], saved['steps'][:, 8]), 'Human movements')
        history[str(index)] = dict(site=loc, **record)
        print(loc, record['n'], record['matched'], record['passed'], flush=True)
        if small:
            prefix[loc] = {k: sha256(v.tobytes()).hexdigest() for k, v in saved.items()}
        else:
            fp = DATA / (loc + '.npz')
            with fp.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[loc] = digest(fp)
    if not small:
        prefix = receipt('smoke')['scores']['prefix']
    return dict(history=history, hashes=hashes, prefix=prefix,
                passed=not small and all(h['passed'] for h in history.values()))


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.273 Matched competitors', 'rivalmean', ARMS, FIELDS
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing run')
    if mode == 'smoke':
        bind(dest, dict(config=setup, scores=run(True)))
        return
    check(receipt('smoke')['config'] == setup, 'Smoke drift')
    check(run(True) == receipt('smoke')['scores'], 'Pilot drift')
    bind(OUT / 'lock.json', setup)
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name=name,
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for label, record in report['history'].items():
            for arm in arms:
                for field in fields:
                    key = arm + '_' + field
                    value = record['learned'][arm][field]
                    expected.setdefault(series + '-' + key, []).append(value)
                    task.get_logger().report_scalar(series, key, value, iteration=int(label))
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
