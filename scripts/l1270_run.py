"""Certify bounded decision training and score the opposite market."""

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
from l1270_movespo import ARMS, FIELDS, LIMIT, TOL, assess, learn, value

BASE = Path('../coordfit-v1268')
PREVIOUS = Path('../wholeout-v1269')
INPUTS = {
    **PRIOR,
    BASE.name: '4a127ee4d0aec8ae649d6022dd836dcd21eab97259c24c87c49ac14e3f8436bb',
    PREVIOUS.name: '37e4e3ea1feb8d5b49a84137e3cc77d2bdb7bc099bf846df255b0684c2419c32',
}


def config():
    files = ['l1-270-movespo.md', 'l1270_run.py', 'l1270_movespo.py', 'test_l1270.py']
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
    for src, (rows, y, _) in sites.items():
        ids, w = rows['qi'], rows['qw']
        initial = learn(ids[:PILOT], w[:PILOT], bank, y[:PILOT])
        prefix[src] = sha256(initial[0].tobytes()).hexdigest()
        if not small:
            check(prefix[src] == receipt('smoke')['scores']['prefix'][src], 'Pilot drift')
        models[src] = initial if small else learn(ids, w, bank, y)
        print(src, len(models[src][2]['trace']), models[src][1], flush=True)
    for index, (src, dst) in enumerate((('es', 'jp'), ('jp', 'es'))):
        source, h, _ = sites[src]
        target, y, mixture = sites[dst]
        params, gap, cert = models[src]
        train = value(source, h, bank, params)
        held = value(target, y, bank, params)
        learned, gate, tests, saved = assess(target, probes[dst], bank, params, mixture)
        gate['train'] = train['spo'] > max(train['raw'], train['ridge'])
        gate['cert'] = bool((gap <= TOL).all())
        history[str(index)] = dict(source=src, destination=dst, tests=tests, gate=gate, learned=learned,
                                   train=train, held=held, gap=gap.tolist(), rounds=len(cert['trace']))
        print(src, dst, learned['spo'], gate, flush=True)
        if not small:
            old = json.loads((BASE / 'results/fit.json').read_text())['scores']
            path = BASE / 'data' / (dst + '.npz')
            check(digest(path) == old['hashes'][dst], 'Baseline')
            with np.load(path, allow_pickle=False) as f:
                for i, j in ((1, 0), (3, 4)):
                    check(np.array_equal(saved['steps'][:, i], f['steps'][:, j]), 'Ridge allocation')
                    check(np.array_equal(saved['diff'][:, :, i], f['diff'][:, :, j]), 'Ridge hybrid')
            fp = DATA / (dst + '.npz')
            with fp.open('xb') as stream:
                np.savez(stream, params=params, **cert, **saved)
            hashes[dst] = digest(fp)
    return dict(history=history, hashes=hashes, prefix=prefix,
                passed=not small and all(all(h['gate'].values()) for h in history.values()))


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.270 Bounded SPO', 'movespo', (*ARMS, 'fair'), FIELDS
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
