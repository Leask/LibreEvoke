"""Fit query-only priorities by averaging exact primary-win directions."""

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
from l1268_run import INPUTS as PRIOR, PILOT, inputs
from l1276_jointfloor import ARMS, FIELDS, evaluate, on_source, training
from l1281_solidangle import CHUNK, COUNT
from l1282_wincap import EPS, MIN_COS, SEED, learn

BASE = Path('../jointfloor-v1276')
PREVIOUS = Path('../solidangle-v1281')
INPUTS = {
    **PRIOR,
    BASE.name: '2d8d332f730c4f6ee29b8826557d244f3528c1c299d9be81a8d96656c99792ce',
    PREVIOUS.name: '591f259d9fdefbc2913a9934e11ad3a62abfc0ee52ec44bfd85401d785d4a72b',
}


def config():
    files = ['l1-282-wincap.md', 'l1282_run.py', 'l1282_wincap.py', 'test_l1282.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    check(json.loads((PREVIOUS / 'results/fit.json').read_text())['scores']['supply'], 'Previous screen')
    check(digest(MODEL) == SPEC['sha256'], 'Model')
    return dict(inputs=INPUTS, head=SPEC['sha256'], files={k: digest(Path(__file__).with_name(k)) for k in files},
                arms=list(ARMS), fields=list(FIELDS), pilot=PILOT, eps=EPS, minimum=MIN_COS,
                seed=SEED, count=COUNT, chunk=CHUNK)


def source(src, dst, rows, index, small):
    c = CHUNK if small else COUNT
    info = json.loads((PREVIOUS / 'results/fit.json').read_text())['scores']
    path = PREVIOUS / 'data' / (src + '.npz')
    check(digest(path) == info['hashes'][src], 'Sphere')
    with np.load(path, allow_pickle=False) as f:
        axes = f['axes'][:, 0, :c]
        signs = f['sphere'][:, :c, :, :2 * len(rows['target'])] % 3 - 1
    old = json.loads((BASE / 'results/fit.json').read_text())['scores']
    check(old['history'][str(index)]['source'] == src, 'Source')
    path = BASE / 'data' / (dst + '.npz')
    check(digest(path) == old['hashes'][dst], 'Baseline')
    with np.load(path, allow_pickle=False) as f:
        prior = f['params']
    return learn(rows, axes, signs, prior, index)


def run(small):
    probes = data(PILOT if small else None)[0]
    sites = {k: inputs(k, small) for k in ('es', 'jp')}
    history, hashes, prefix = {}, {}, {}
    bank = head()[0]
    models = {}
    pairs = (('es', 'jp'), ('jp', 'es'))
    for index, (src, dst) in enumerate(pairs):
        models[src] = source(src, dst, probes[src], index, small)
        params, info, perm = models[src]
        print(src, info, flush=True)
        if small:
            prefix[src] = sha256(params.tobytes() + perm.tobytes()).hexdigest()
    for index, (src, dst) in enumerate(pairs):
        rows, _, local = sites[src]
        target, _, mixture = sites[dst]
        params, info, perm = models[src]
        train = training(rows, local, bank, params)
        learned, gate, tests, saved = evaluate(target, probes[dst], mixture, bank, params)
        gate['stable'] = info['cap']['stable']
        history[str(index)] = dict(source=src, destination=dst, tests=tests, gate=gate, learned=learned,
                                   train=train, local=on_source(probes[src], bank, params), **info)
        print(src, dst, learned['joint'], gate, flush=True)
        if not small:
            with np.load(BASE / 'data' / (dst + '.npz'), allow_pickle=False) as f:
                for key, dim in (('steps', 1), ('diff', 2)):
                    a = np.take(saved[key], [1, 4], axis=dim)
                    b = np.take(f[key], [1, 4], axis=dim)
                    check(np.array_equal(a, b), 'Single task replay')
            fp = DATA / (dst + '.npz')
            with fp.open('xb') as stream:
                np.savez(stream, params=params, perm=perm, **saved)
            hashes[dst] = digest(fp)
    if not small:
        prefix = receipt('smoke')['scores']['prefix']
    return dict(history=history, hashes=hashes, prefix=prefix,
                passed=not small and all(all(h['gate'].values()) for h in history.values()))


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.282 Primary wins', 'wincap', (*ARMS, 'fair'), FIELDS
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
