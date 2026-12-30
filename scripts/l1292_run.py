"""Measure ranking transfer with one additional role-response feature."""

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
from l1292_rolerank import (
    ARMS, FIELDS, RIDGE, design, evaluate, extra, learn,
)

FIRST = Path('../slotmoment-v1289b')
PREVIOUS = Path('../roleview-v1291')
INPUTS = {
    **PRIOR,
    'separate-v1211': '0b8f21d96c986b71e5b4f5b4ad9f59a91576bc23a6cb0bcb7383984cb6d93cc3',
    FIRST.name: '37f8f5de63faa015cf5b878683c497d16a5896785763b62bf5b152e8ce26ed2e',
    PREVIOUS.name: '336f87d8827965bf864024e36b57c9f26665f28739cf6890d98dbe4fab6fc753',
}


def config():
    files = ['l1-292-rolerank.md', 'l1292_run.py', 'l1292_rolerank.py', 'test_l1292.py']
    for name, sha in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == sha, 'Prior')
    check(json.loads((PREVIOUS / 'results/fit.json').read_text())['scores']['passed'], 'Previous screen')
    check(digest(MODEL) == SPEC['sha256'], 'Head')
    return dict(inputs=INPUTS, files={k: digest(Path(__file__).with_name(k)) for k in files},
                ridge=RIDGE, head=SPEC['sha256'],
                arms=list(ARMS), fields=list(FIELDS), pilot=PILOT)


def checked(folder, key):
    path = folder / 'data' / (key + '.npz')
    scores = json.loads((folder / 'results/fit.json').read_text())['scores']
    check(digest(path) == scores['hashes'][key], 'Frozen action data')
    return np.load(path, allow_pickle=False)


def run(small):
    names = ('es', 'jp')
    sites = {k: inputs(k, small) for k in names}
    bank = head()[0]
    probes = data(PILOT if small else None)[0]
    history, hashes, prefix, storage = {}, {}, {}, {}
    for loc in names:
        rows = sites[loc][0]
        parts = []
        for key, batch in (('lists', rows), ('probes', probes[loc])):
            name = key + '_' + loc
            n = len(batch['qi'])
            with checked(PREVIOUS, name) as f:
                view = f['view'][:n]
                check(np.array_equal(view[:, 0].astype('e'), batch['qw']), 'Order')
                z = extra(batch['qi'], view, f['residual'][:n])
            prefix[name] = sha256(z[:PILOT].tobytes()).hexdigest()
            if not small:
                check(prefix[name] == receipt('smoke')['scores']['prefix'][name], 'Pilot inputs')
            parts.append(z)
        with np.load(TEACHER / 'data' / (loc + '.npz'), allow_pickle=False) as f:
            human = f['axes'][:len(rows['qi']), :, 0]
        params = learn(design(rows, bank), parts[0], human)
        storage[loc] = dict(z=parts[0], other=parts[1], params=params)
    files = {}
    for idx, src in enumerate(names):
        dst = names[1 - idx]
        params, b = storage[src]['params'], storage[dst]
        rows, _, mix = sites[dst]
        output = evaluate(rows, probes[dst], mix, bank, b['z'], b['other'], params)
        learned, gate, tests, transitions, saved = output
        if not small:
            with checked(FIRST, dst) as f:
                check(np.allclose(f['signed'][0], params['signed'], rtol=0., atol=1.e-10), 'First fit')
                check(np.array_equal(f['steps'][:, 1], saved['steps'][:, 1]), 'First lists')
                check(np.array_equal(f['step_signed'], saved['step_signed']), 'First probes')
        history[str(idx)] = dict(source=src, destination=dst, learned=learned,
                                 gate=gate, tests=tests, transitions=transitions,
                                 coeff=params['coeff'].tolist())
        files[dst] = dict(**saved, **params)
        print(src, dst, learned['dd'], gate, flush=True)
    if not small:
        for loc in names:
            path = DATA / (loc + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **files[loc])
            hashes[loc] = digest(path)
    passed = not small and all(all(r['gate'].values()) for r in history.values())
    return dict(history=history, hashes=hashes, prefix=prefix, passed=passed)


def main():
    from clearml import Task

    setup = config()
    name = 'L1.292 Role ranking'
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
