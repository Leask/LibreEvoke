"""Check conditional fit stability on the original query grid."""

import argparse
import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l1203_masscurve import LIMIT, RIDGE, STEPS
from l1216_companions import basis, companions
from l1218_run import SOURCE, TRAIN
from l1219_run import INPUTS as PRIOR, OLD
from l1220_pairnoise import DRAWS, PILOT, SEED, decision, estimate, grid

REF = Path('../factorbank-v1219')
INPUTS = {**PRIOR, REF.name: 'e8a059a1b33d4bac5a50f2326836a82a26c26a9c1afb76c1825b9a0fa54103c4'}
FIELDS = ('switch', 'median', 'p95', 'exceed', 'angle', 'degrees', 'angle95')


def config():
    files = ['l1-220-pairnoise.md', 'l1220_pairnoise.py', 'l1220_run.py', 'test_l1220.py']
    for name, h in INPUTS.items():
        check(digest(Path('..') / name / 'results/fit.json') == h, name)
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                inputs=INPUTS, pilot=PILOT, draws=DRAWS, seed=SEED, fields=list(FIELDS),
                steps=STEPS, limit=LIMIT, ridge=RIDGE)


def meta(folder):
    return json.loads((folder / 'results/fit.json').read_text())['scores']


def read_arrays(root, name, sha, *keys):
    path = root / 'data' / (name + '.npz')
    check(digest(path) == sha, 'Input archive')
    with np.load(path, allow_pickle=False) as z:
        return [z[k] for k in keys]


def run(small):
    from hashlib import sha256

    ref, fit = meta(REF), meta(TRAIN)
    weights = {r['source']: np.array(r['learned']['full']['beta']) for r in fit['history'].values()}
    ids, w = read_arrays(OLD, 'fit', meta(OLD)['data'], 'qi', 'qw')
    summary, hashes, prefix = {}, {}, {}
    for i, loc in enumerate(('es', 'jp')):
        other = 'jp' if loc == 'es' else 'es'
        bank, = read_arrays(SOURCE, loc, meta(SOURCE)['hashes'][loc], 'qi')
        matrix, = read_arrays(TRAIN, loc, fit['hashes'][loc], 'design_full')
        f = basis(w, companions(ids, bank, False))['full']
        move = grid(ids, w, f)
        names = [k[0] + loc[0] for k in (loc, other)]
        prior = read_arrays(REF, 'fit', ref['data'], *['step_' + k for k in names])
        for k, step in zip((loc, other), prior, strict=True):
            check(np.array_equal(move(weights[k]), step), 'Action replay')
        result, saved = estimate(matrix, weights[loc], weights[other], move,
                                 SEED + i, PILOT if small else DRAWS)
        check(abs(result['switch'] - ref['edges']['tables']['weight'][i]['distance']) < 1.e-12, 'Reference')
        prefix[loc] = {k: sha256(x[:PILOT].tobytes()).hexdigest() for k, x in saved.items()}
        summary[loc] = result
        print(loc, result['switch'], result['median'], result['p95'], flush=True)
        if not small:
            check(receipt('smoke')['scores']['prefix'][loc] == prefix[loc], 'Pilot drift')
            path = DATA / (loc + '.npz')
            with path.open('xb') as stream:
                np.savez(stream, **saved)
            hashes[loc] = digest(path)
    return dict(history=summary, hashes=hashes, prefix=prefix, result=decision(summary))


def main():
    from clearml import Task

    setup = config()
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
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.220 Paired coefficient noise',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for i, loc in enumerate(('es', 'jp')):
            for key in FIELDS:
                value = report['history'][loc][key]
                expected.setdefault('pairnoise-' + key, []).append(value)
                task.get_logger().report_scalar('pairnoise', key, value, iteration=i)
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
