"""Separate in-sample fit from whole-query deletion and market shift."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l1239_run import MODEL, SPEC, head
from l1268_run import INPUTS as PRIOR, PILOT, inputs
from l1269_wholeout import ARMS, FIELDS, evaluate, solve

PREVIOUS = Path('../coordfit-v1268')
INPUTS = {**PRIOR, PREVIOUS.name: '4a127ee4d0aec8ae649d6022dd836dcd21eab97259c24c87c49ac14e3f8436bb'}


def config():
    files = ['l1-269-wholeout.md', 'l1269_run.py', 'l1269_wholeout.py', 'test_l1269.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    check(not json.loads((PREVIOUS / 'results/fit.json').read_text())['scores']['passed'], 'Previous screen')
    check(digest(MODEL) == SPEC['sha256'], 'Model')
    return dict(inputs=INPUTS, head=SPEC['sha256'], files={k: digest(Path(__file__).with_name(k)) for k in files},
                arms=list(ARMS), fields=list(FIELDS), pilot=PILOT)


def run(small):
    bank = head()[0]
    n = PILOT if small else 2048
    history, hashes, prefix, sites = {}, {}, {}, {}
    old = json.loads((PREVIOUS / 'results/fit.json').read_text())['scores']
    for loc in ('es', 'jp'):
        rows, y, mixture = inputs(loc, small)
        ids, w = rows['qi'], rows['qw']
        pilot = solve(ids[:PILOT], w[:PILOT], bank, y[:PILOT])
        prefix[loc] = {k: sha256(np.asarray(v).tobytes()).hexdigest() for k, v in pilot.items()}
        if not small:
            check(prefix[loc] == receipt('smoke')['scores']['prefix'][loc], 'Pilot drift')
        state = pilot if small else solve(ids, w, bank, y)
        sites[loc] = rows, y, mixture, state
    for index, (loc, other) in enumerate((('es', 'jp'), ('jp', 'es'))):
        rows, y, mixture, state = sites[loc]
        previous = PREVIOUS / 'data' / (loc + '.npz')
        check(digest(previous) == old['hashes'][loc], 'Previous data')
        with np.load(previous, allow_pickle=False) as f:
            # Foreign reference always uses the frozen full fit, even in smoke.
            info, saved = evaluate(rows, y, state, f['signals'][:n, 0], mixture)
            if not small:
                check(np.allclose(sites[other][3]['param'], f['params'][:, [0, 4]], rtol=1.e-9, atol=1.e-9), 'Refit')
            check(np.array_equal(saved['steps'][:, 2], f['steps'][:n, 0]), 'Foreign step')
            check(np.array_equal(saved['values'][:, 2], f['values'][:n, 0]), 'Pure')
            check(np.array_equal(saved['diff'][:, :, 2], f['diff'][:n, :, 0]), 'Hybrid')
        history[str(index)] = dict(destination=loc, **info)
        print(loc, info['loss'], info['gate'], flush=True)
        if not small:
            fp = DATA / (loc + '.npz')
            with fp.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[loc] = digest(fp)
    passed = not small and all(h['gate']['pure'] and h['gate']['screen'] for h in history.values())
    return dict(history=history, hashes=hashes, prefix=prefix, passed=passed)


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.269 Block deletion', 'wholeout', ARMS, FIELDS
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
