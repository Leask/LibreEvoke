"""Compare cross-product and within-panel priors with fixed costs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l1216_run import data
from l1239_run import MODEL, SPEC, head
from l1268_run import INPUTS as PRIOR, PILOT, TEACHER, inputs
from l1290_pairmoment import (
    ARMS, BOOT, FIELDS, POLICIES, RIDGE, SEED, STEPS, account, design, evaluate, learn,
)

PREVIOUS = Path('../slotmoment-v1289b')
INPUTS = {
    **PRIOR,
    'separate-v1211': '0b8f21d96c986b71e5b4f5b4ad9f59a91576bc23a6cb0bcb7383984cb6d93cc3',
    PREVIOUS.name: '37f8f5de63faa015cf5b878683c497d16a5896785763b62bf5b152e8ce26ed2e',
}


def config():
    files = ['l1-290-pairmoment.md', 'l1290_run.py', 'l1290_pairmoment.py', 'test_l1290.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    check(not json.loads((PREVIOUS / 'results/fit.json').read_text())['scores']['passed'], 'Previous screen')
    check(digest(MODEL) == SPEC['sha256'], 'Head')
    return dict(inputs=INPUTS, files={k: digest(Path(__file__).with_name(k)) for k in files},
                seed=SEED, boot=BOOT, steps=STEPS, ridge=RIDGE, head=SPEC['sha256'],
                arms=list(ARMS), fields=list(FIELDS), pilot=PILOT)


def run(small):
    names = ('es', 'jp')
    sites = {k: inputs(k, small) for k in names}
    history, hashes, prefix, storage, before = {}, {}, {}, {}, {}
    prior = json.loads((PREVIOUS / 'results/fit.json').read_text())['scores']
    for idx, loc in enumerate(names):
        rows = sites[loc][0]
        n = len(rows['qi'])
        with np.load(TEACHER / 'data' / (loc + '.npz'), allow_pickle=False) as f:
            axes = f['axes'][:n][:, :, [0, 7]]
        path = PREVIOUS / 'data' / (loc + '.npz')
        check(digest(path) == prior['hashes'][loc], 'Previous actions')
        with np.load(path, allow_pickle=False) as f:
            steps = f['steps'][:n, :len(POLICIES)]
            z = f['z'][:n]
        prefix[loc] = sha256(steps[:PILOT].tobytes() + z[:PILOT].tobytes()).hexdigest()
        if not small:
            check(prefix[loc] == receipt('smoke')['scores']['prefix'][loc], 'Input drift')
        before[loc] = account(steps, axes, idx, [1, 2])
        storage[loc] = dict(z=z, axes=axes)
        print(loc, before[loc]['n'], before[loc]['delta'], flush=True)

    bank = head()[0]
    probes = data(PILOT if small else None)[0]
    for idx, src in enumerate(names):
        x = storage[src]
        replay = design(sites[src][0], bank)
        check(np.allclose(x['z'], replay, rtol=0., atol=1.e-11), 'Frozen inputs')
        x['params'] = learn(x['z'], x['axes'], idx)
    files = {}
    for idx, src in enumerate(names):
        dst = names[1 - idx]
        params, b = storage[src]['params'], storage[dst]
        rows, _, mix = sites[dst]
        learned, gate, tests, saved = evaluate(rows, probes[dst], mix, bank, b['z'], params)
        held = account(saved['steps'][:, :len(POLICIES)], b['axes'], 1 - idx, [4])
        history[str(idx)] = dict(source=src, destination=dst, held=held, learned=learned,
                                 gate=gate, tests=tests)
        files[dst] = dict(**saved, **params)
        print(src, dst, learned['power'], gate, flush=True)
    if not small:
        for loc in names:
            path = DATA / (loc + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **files[loc])
            hashes[loc] = digest(path)
    passed = not small and all(all(r['gate'].values()) for r in history.values())
    return dict(history=history, hashes=hashes, prefix=prefix, before=before, passed=passed)


def main():
    from clearml import Task

    setup = config()
    name = 'L1.290 Paired moments'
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
        for series, arms, fields in (('history', (*ARMS, 'fair'), FIELDS),):
            for label, record in report[series].items():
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
