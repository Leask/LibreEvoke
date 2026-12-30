"""Train a joint query policy on conditional exact sets."""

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
from l1274_setrank import learn as reference
from l1275_rankbands import ARMS, FIELDS, LIMIT, TOL, evaluate, learn, training

BASE = PREVIOUS = Path('../setrank-v1274')
INPUTS = {
    **PRIOR,
    PREVIOUS.name: '7c9e4d7b9d1935af9fdfc4527b57773972ab7b4f198f82c856176f449b0236e1',
}


def config():
    files = ['l1-275-rankbands.md', 'l1275_run.py', 'l1275_rankbands.py', 'test_l1275.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    check(not json.loads((PREVIOUS / 'results/fit.json').read_text())['scores']['passed'], 'Previous screen')
    check(digest(MODEL) == SPEC['sha256'], 'Model')
    return dict(inputs=INPUTS, head=SPEC['sha256'], files={k: digest(Path(__file__).with_name(k)) for k in files},
                arms=list(ARMS), fields=list(FIELDS), pilot=PILOT, limit=LIMIT, tol=TOL)


def run(small):
    probes = data(PILOT if small else None)[0]
    sites = {k: inputs(k, small) for k in ('es', 'jp')}
    history, hashes, prefix = {}, {}, {}
    bank = head()[0]
    models = {}
    for src, (rows, y, mix) in sites.items():
        if small:
            prior = reference(rows, y, mix, bank)[0][:, 0]
        else:
            dest = 'jp' if src == 'es' else 'es'
            path = BASE / 'data' / (dest + '.npz')
            old = json.loads((BASE / 'results/fit.json').read_text())['scores']
            check(digest(path) == old['hashes'][dest], 'Frozen comparison')
            with np.load(path, allow_pickle=False) as f:
                prior = f['params'][:, 0]
        params, info = learn(rows, mix, bank, prior)
        models[src] = params, info
        print(src, info['usable'], info['fits']['bands'], flush=True)
        if small:
            prefix[src] = sha256(params.tobytes()).hexdigest()
    for index, (src, dst) in enumerate((('es', 'jp'), ('jp', 'es'))):
        source, _, local = sites[src]
        target, _, mixture = sites[dst]
        params, info = models[src]
        train = training(source, local, bank, params)
        learned, gate, tests, saved = evaluate(target, probes[dst], mixture, bank, params)
        gate['cert'] = all(x['certified'] for x in info['fits'].values())
        history[str(index)] = dict(source=src, destination=dst, tests=tests, gate=gate, learned=learned,
                                   train=train, **info)
        print(src, dst, learned['bands'], gate, flush=True)
        if not small:
            old = json.loads((BASE / 'results/fit.json').read_text())['scores']
            path = BASE / 'data' / (dst + '.npz')
            check(digest(path) == old['hashes'][dst], 'Baseline')
            with np.load(path, allow_pickle=False) as f:
                check(np.array_equal(saved['steps'][:, 4], f['steps'][:, 0]), 'Set allocation')
                check(np.array_equal(saved['diff'][:, :, 4], f['diff'][:, :, 0]), 'Set hybrid')
            fp = DATA / (dst + '.npz')
            with fp.open('xb') as stream:
                np.savez(stream, params=params, **saved)
            hashes[dst] = digest(fp)
    if not small:
        prefix = receipt('smoke')['scores']['prefix']
    return dict(history=history, hashes=hashes, prefix=prefix,
                passed=not small and all(all(h['gate'].values()) for h in history.values()))


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.275 Angular neighborhoods', 'rankbands', (*ARMS, 'fair'), FIELDS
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
