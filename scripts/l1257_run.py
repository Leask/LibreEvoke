"""Distinguish a good slot choice from a good signed interaction."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l1246_run import LISTS, INPUTS as PRIOR, subset
from l1257_slotmix import ARMS, FIELDS, PILOT, SEED, TESTS, evaluate

TEACHER = Path('../farvote-v1251')
FEATURES = Path('../coact-v1255')
REPLAY = Path('../coactrank-v1256')
INPUTS = {
    REPLAY.name: '8c497d79da73494f1be8afc9d3ac9bbaabc7c3a7917e6da7250d52c11cc08d54',
    LISTS.name: PRIOR[LISTS.name],
    TEACHER.name: '0c907cd56e67c94df4244aece216771a6ecf80391d2cfe55264eada175ddf52c',
    FEATURES.name: '28530347f46ae947865b219aca73152b63b9eadfcae4c127ff129fa470a2e039',
}


def config():
    files = ['l1-257-slotmix.md', 'l1257_run.py', 'l1257_slotmix.py', 'test_l1257.py']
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
        for folder in (FEATURES, TEACHER, REPLAY):
            prior_run = json.loads((folder / 'results/fit.json').read_text())['scores']
            path = folder / 'data' / (loc + '.npz')
            check(digest(path) == prior_run['hashes'][loc], 'Reference')
        check(json.loads((FEATURES / 'results/fit.json').read_text())['scores']['passed'], 'Stability')
        with np.load(FEATURES / 'data' / (loc + '.npz'), allow_pickle=False) as f:
            x = f['u'][:n, :, 0]
        with np.load(REPLAY / 'data' / (loc + '.npz'), allow_pickle=False) as f:
            anchors = f['steps'][:n][:, :, [1, 2, 6]]
        with np.load(TEACHER / 'data' / (loc + '.npz'), allow_pickle=False) as f:
            record, saved = evaluate(data, x, f['axes'][:n], anchors, index)
        history[str(index)] = dict(site=loc, **record)
        print(loc, record['tests'], flush=True)
        prefix[loc] = {k: sha256(v[:PILOT].tobytes()).hexdigest() for k, v in saved.items()}
        if not small:
            check(prefix[loc] == receipt('smoke')['scores']['prefix'][loc], 'Pilot')
            fp = DATA / (loc + '.npz')
            with fp.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[loc] = digest(fp)
    decision = {k: not small and all(h['tests'][k]['passed'] for h in history.values())
                for k in TESTS}
    return dict(history=history, hashes=hashes, prefix=prefix, decision=decision)


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.257 Slot leverage and interactions', 'slotmix', ARMS, FIELDS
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
