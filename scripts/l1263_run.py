"""Replay query token covariance against aligned and broken columns."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l1246_run import LISTS, INPUTS as PRIOR, subset
from l1263_tokenfield import ARMS, FIELDS, PILOT, SEED, evaluate

TEACHER = Path('../farvote-v1251')
FEATURES = Path('../tokendrop-v1261')
INPUTS = {
    LISTS.name: PRIOR[LISTS.name],
    TEACHER.name: '0c907cd56e67c94df4244aece216771a6ecf80391d2cfe55264eada175ddf52c',
    FEATURES.name: '2adc7b23a6ccfcb96e9b1f42947d353cd71c6b1acdba937b5cdb12ce62bf18c3',
}


def config():
    files = ['l1-263-tokenfield.md', 'l1263_run.py', 'l1263_tokenfield.py', 'test_l1263.py']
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
        n = len(data['length'])
        key = 'lists_' + loc
        for folder, tag in ((FEATURES, key), (TEACHER, loc)):
            prior_run = json.loads((folder / 'results/fit.json').read_text())['scores']
            path = folder / 'data' / (tag + '.npz')
            check(digest(path) == prior_run['hashes'][tag], 'Reference')
        with np.load(FEATURES / 'data' / (key + '.npz'), allow_pickle=False) as f:
            count = f['count'][:n]
            original, value = f['original'][:n], f['value'][:int(count.sum())]
        with np.load(TEACHER / 'data' / (loc + '.npz'), allow_pickle=False) as f:
            record, saved = evaluate(data, original, count, value, f['axes'][:n], f['steps'][:n, :, 0])
        history[str(index)] = dict(site=loc, **record)
        print(loc, record['learned']['coherent'], record['primary'], flush=True)
        prefix[loc] = {k: sha256(v[:PILOT].tobytes()).hexdigest() for k, v in saved.items()}
        if not small:
            check(prefix[loc] == receipt('smoke')['scores']['prefix'][loc], 'Pilot')
            fp = DATA / (loc + '.npz')
            with fp.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[loc] = digest(fp)
    passed = not small and all(h['primary']['passed'] for h in history.values())
    return dict(history=history, hashes=hashes, prefix=prefix, passed=passed)


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.263 Shared token changes', 'tokenfield', ARMS, FIELDS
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
