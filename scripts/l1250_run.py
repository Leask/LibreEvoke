"""Evaluate reach-scaled influence within TRAIN lists."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l1246_run import LISTS, INPUTS as PRIOR, subset
from l1250_influence import ARMS, FIELDS, PILOT, SEED, evaluate

TEACHER = Path('../halfcross-v1248')
INPUTS = {
    LISTS.name: PRIOR[LISTS.name],
    TEACHER.name: '572925ff6d5e01e9d3b2281e0d5f03e2853dc0f03b6c1c96b7c3f81af47467fd',
    'credit-v1249': '32a31509fac5fd236d9d523fda36009f0041f8b364ef474927898966cb054934',
}


def config():
    files = ['l1-250-influence.md', 'l1250_run.py', 'l1250_influence.py', 'test_l1250.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    return dict(inputs=INPUTS, files={k: digest(Path(__file__).with_name(k)) for k in files},
                seed=SEED, arms=list(ARMS), fields=list(FIELDS), pilot=PILOT)


def run(small):
    prior = json.loads((LISTS / 'results/fit.json').read_text())['scores']
    history, hashes, prefix = {}, {}, {}
    for index, loc in enumerate(('es', 'jp')):
        path = LISTS / 'data' / (loc + '.npz')
        check(digest(path) == prior['hashes'][loc], 'Codes')
        with np.load(path, allow_pickle=False) as f:
            check(len(f['length']) == 2048, 'Lists')
            data = subset(f, PILOT if small else len(f['length']))
        teacher = json.loads((TEACHER / 'results/fit.json').read_text())['scores']
        path = TEACHER / 'data' / (loc + '.npz')
        check(digest(path) == teacher['hashes'][loc], 'Sampled')
        n = len(data['length'])
        with np.load(path, allow_pickle=False) as f:
            record, saved = evaluate(data, f['steps'][:n, :, 0], f['active'][:n, :, 0] > 0,
                                     f['values'][:n, :, 0])
        history[str(index)] = dict(site=loc, **record)
        print(loc, record['joint'], record['silent'], record['gate'], flush=True)
        prefix[loc] = {k: sha256(v[:PILOT].tobytes()).hexdigest() for k, v in saved.items()}
        if not small:
            check(prefix[loc] == receipt('smoke')['scores']['prefix'][loc], 'Pilot')
            fp = DATA / (loc + '.npz')
            with fp.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[loc] = digest(fp)
    return dict(history=history, hashes=hashes, prefix=prefix,
                passed=not small and all(h['gate'] for h in history.values()))


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.250 Reach-scaled influence', 'influence', ARMS, FIELDS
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
