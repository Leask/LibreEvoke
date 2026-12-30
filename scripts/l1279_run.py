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
from l1276_jointfloor import ARMS, FIELDS, LIMIT, TOL, evaluate, on_source, training
from l1277_rayfloor import allocations
from l1279_oddmask import learn

BASE = PREVIOUS = Path('../rayfloor-v1277')
INPUTS = {
    **PRIOR,
    'winledger-v1278': 'cb39035f4b9a62bd3105218c39a32e5b0b6747ad88769992827f61b9bedbe35a',
    PREVIOUS.name: 'dd420df18bb6fadfa5b5dfc274e5dcb56996947414cfd6b149a456fcc4b07d51',
}


def config():
    files = ['l1-279-oddmask.md', 'l1279_run.py', 'l1279_oddmask.py', 'test_l1279.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    check(not json.loads((PREVIOUS / 'results/fit.json').read_text())['scores']['passed'], 'Previous screen')
    ledger = json.loads(Path('../winledger-v1278/results/fit.json').read_text())['scores']
    check(ledger['majority']['locked'] and ledger['majority']['even'], 'Attribution')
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
        params, info = learn(rows, mix, probes[src], bank)
        models[src] = params, info
        print(src, info['usable'], info['fits']['joint'], flush=True)
        if small:
            prefix[src] = sha256(params.tobytes()).hexdigest()
    for index, (src, dst) in enumerate((('es', 'jp'), ('jp', 'es'))):
        source, _, local = sites[src]
        target, _, mixture = sites[dst]
        params, info = models[src]
        train = training(source, local, bank, params)
        learned, gate, tests, saved = evaluate(target, probes[dst], mixture, bank, params)
        counts = []
        for dat, steps in ((target, saved['steps'][:, 0]), (probes[dst], saved['step_joint'])):
            delta, count = allocations(dat, bank, params, info['fits']['joint']['ratio'])
            check(np.array_equal(steps, delta), 'Action drift')
            counts.append(count)
        info['external_changed'] = counts
        gate['cert'] = all(x['certified'] for x in info['fits'].values())
        history[str(index)] = dict(source=src, destination=dst, tests=tests, gate=gate, learned=learned,
                                   train=train, local=on_source(probes[src], bank, params), **info)
        print(src, dst, learned['joint'], gate, flush=True)
        if not small:
            old = json.loads((BASE / 'results/fit.json').read_text())['scores']
            path = BASE / 'data' / (dst + '.npz')
            check(digest(path) == old['hashes'][dst], 'Baseline')
            with np.load(path, allow_pickle=False) as f:
                check(np.array_equal(saved['steps'][:, 4], f['steps'][:, 0]), 'Original ray allocation')
                check(np.array_equal(saved['diff'][:, :, 4], f['diff'][:, :, 0]), 'Original ray hybrid')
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
    name, series, arms, fields = 'L1.279 Reachable signed supervision', 'oddmask', (*ARMS, 'fair'), FIELDS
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
