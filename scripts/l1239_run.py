"""Cross-market TRAIN prediction from a frozen encoder projection."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from safetensors import safe_open

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l19_context import SPEC
from l1212_run import SOURCE, SHA
from l1216_companions import CHUNK
from l1216_run import data
from l1238_opensignal import DRAWS
from l1239_headplace import ARMS, CONTROLS, FIELDS, SEED, features, fit, gates, metrics, select

PREV = Path('../opensignal-v1238')
SHA238 = '695e55bdca71ac6b2882b0405f21a19f8a7151c368c8dae0d9fe322d59444ed1'
MODEL = Path('../models') / SPEC['name'] / SPEC['revision'] / 'model.safetensors'


def config():
    files = ['l1-239-headplace.md', 'l1239_run.py', 'l1239_headplace.py', 'test_l1239.py']
    inputs = {SOURCE.name: SHA, PREV.name: SHA238}
    for name, h in inputs.items():
        check(digest(Path('..') / name / 'results/fit.json') == h, name)
    check(digest(MODEL) == SPEC['sha256'], 'Model')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=inputs, chunk=CHUNK, draws=DRAWS, seed=SEED, head=SPEC['sha256'],
                arms=list(ARMS), fields=list(FIELDS))


def head():
    with safe_open(MODEL, framework='numpy') as f:
        v = f.get_tensor('head.W_enc').T.astype(float)
        b = f.get_tensor('head.b_enc') - v @ f.get_tensor('head.b_dec')
        gate = f.get_tensor('head.gate_relu_phi').astype(float)
    norm = np.linalg.norm(v, axis=1)
    check(v.shape == (32768, 768) and norm.min() > 0., 'Projection')
    order = np.random.default_rng(SEED).permutation(len(v))
    return v / norm[:, None], norm, b, gate, order


def run(small):
    prior = json.loads((PREV / 'results/fit.json').read_text())['scores']
    check(prior['decision'] == dict(position=True, signed=False), 'Prior')
    rows, _ = data(None)
    model = head()
    banks, inputs, history, prefix, hashes = {}, {}, {}, {}, {}
    for name, row in rows.items():
        path = PREV / 'data' / (name + '.npz')
        check(digest(path) == prior['hashes'][name], 'Position labels')
        ids, w = row['qi'], row['qw'].astype(float)
        x, bins = features(model, ids, w)
        with np.load(path, allow_pickle=False) as f:
            check(np.array_equal(bins, f['bins'].reshape(-1, 64)), 'Eligibility')
            private = f['gains'].reshape(-1, 3, 2, 64)[:, 1:]
        banks[name] = fit(x, bins, ids, private)
        inputs[name] = (x, bins, ids, w)
    for i, name in enumerate(('es', 'jp')):
        source = 'jp' if name == 'es' else 'es'
        params = banks[source]
        size = 2 * CHUNK if small else len(rows[name]['qi'])
        x, bins, ids, w = (a[:size] for a in inputs[name])
        picks = select(params, x, bins, ids, w)
        for j in (0, size - 1):
            a, b = ids[j:j + 1], w[j:j + 1]
            check(np.array_equal(select(params, *features(model, a, b), a, b)[0], picks[j]), 'Single')
        with np.load(PREV / 'data' / (name + '.npz'), allow_pickle=False) as f:
            gains = f['gains'].reshape(-1, 3, 2, 64)[:size, 0]
            base = f['base'].reshape(-1, 3)[:size, 0]
            local = f['local'].reshape(-1, 3)[:size, 0]
        learned, paired = metrics(picks, bins, base, local, gains)
        gate, lower = gates(learned, paired)
        history[str(i)] = dict(source=source, destination=name, learned=learned,
                               lower=lower, gate=gate, coeff={k: b.tolist() for k, b in params.items()})
        saved = dict(features=x, picks=picks.astype(float), paired=paired)
        prefix[name] = {k: sha256(v[:2 * CHUNK].tobytes()).hexdigest() for k, v in saved.items()}
        print(name, gate, learned['geometry'], flush=True)
        if not small:
            check(prefix[name] == receipt('smoke')['scores']['prefix'][name], 'Pilot drift')
            path = DATA / (name + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[name] = digest(path)
    direction = {k: all(h['gate'][k] for h in history.values()) for k in CONTROLS}
    return dict(history=history, hashes=hashes, prefix=prefix, direction=direction)


def main():
    from clearml import Task

    setup = config()
    name, series, arms, fields = 'L1.239 Frozen head geometry', 'headplace', ARMS, FIELDS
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
