"""Directly learn one-corner odds from independent inputs."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l15_scale import verify_trace
from l15_slates import OUT, receipt
from l123_run import prepare
from l154_run import data
from l156_response import hits
from l168_run import states
from l172_diagonal import SPEC, dictionary
from l189_exclusive import SEED, covariates, geometry, targets, weights
from l189_run import catalog, metrics
from l191_odds import ARMS, train

PARENT = '4efab42a79a57b31df5952a87feedd328200c0d882556425cd3dce3dc6803dc5'
CONTROL = '512c001fa945cf725c0c67cb8ebb94e52037269b520391c3c55c08b384cd0ffa'


def config():
    files = ['l1-91-odds.md', 'l191_odds.py', 'l191_run.py', 'test_l191.py']
    check(digest(Path('../dependence-v190/results/fit.json')) == PARENT, 'Parent')
    check(digest(Path('../exclusive-v189/results/fit.json')) == CONTROL, 'Exposure')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files},
                parent=PARENT, control=CONTROL, model=SPEC['sha256'], seed=SEED)


def run(small):
    with chdir('../exclusive-v189'):
        ref = receipt('smoke' if small else 'fit')['scores']
    idle()
    db = prepare()
    rect = catalog(db)
    q, d, _, keys = data(db)
    ids, keys[:, 0] = np.unique(keys[:, 0], return_inverse=True)
    q = q[ids]
    hit = hits(q, d, keys)
    used, count, y = targets(rect, hit[0], hit[1], len(keys))
    row, atom, left, right = [v[used] for v in hit]
    group = db['group'][row]
    mass = left.astype(float) * right * count
    blocks = db['block'][row]
    sides = ('query', 'document')
    extra = {}
    head = dictionary()[0]
    idle()
    torch.use_deterministic_algorithms(True)
    head = torch.nn.functional.normalize(head.cuda())
    perm = np.random.default_rng(SEED + 2).permutation(len(head))
    rotated = head[torch.as_tensor(perm, device='cuda')]
    for i, side in enumerate(sides):
        mat, names = (q, ids) if i == 0 else (d, np.unique(db['ids']))
        context = states(mat, names, side)
        extra[side] = geometry(mat, keys[row, i], atom, context, head, SEED + i)
        shared = geometry(mat, keys[row, i], atom, context, rotated, SEED + i)
        extra[side]['shared'] = shared['learned']
        del context, shared
    output = {k: np.full(len(y), np.nan) for k in ARMS}
    history = {}
    for fold in ([1] if small else np.unique(blocks)):
        held = blocks == fold
        keep = ~held
        support = db['block'] != fold
        wt = weights(group[keep], mass[keep])
        old = ref['history'][str(fold)]
        xs = []
        for i, side in enumerate(sides):
            mat, val = (q, left) if i == 0 else (d, right)
            ids = np.unique(keys[support, i])
            check(not np.intersect1d(ids, keys[~support, i]).size, 'Text leak')
            x = covariates(mat, ids, keys[row, i], atom, val)
            xs.append({a: np.column_stack([x, z]) for a, z in extra[side].items()})
        prior = [old[side]['learned'] for side in sides]
        values, params = train(xs, prior, y[:, 2], wt, keep)
        del xs
        for arm in ARMS:
            output[arm][held] = values[arm][held]
        part = metrics(y[held, 2], {a: v[held] for a, v in values.items()}, mass[held], group[held])
        for key, v in part['product'].items():
            check(np.allclose(v, old['held']['learned'][key], atol=1.e-8, rtol=0.), 'Product')
        history[str(fold)] = dict(heads=params, held=part, n=int(held.sum()), count=int(count[held].sum()))
        print(fold, {a: round(v['component'][0], 6) for a, v in part.items()})
    keep = blocks == 1 if small else np.ones(len(y), bool)
    report = metrics(y[keep, 2], {a: v[keep] for a, v in output.items()}, mass[keep], group[keep])
    check(count[keep].sum() == ref['count'] and keep.sum() == ref['n'], 'Exposures')
    return dict(history=history, metrics=report, rectangles=len(rect), n=int(keep.sum()),
                count=int(count[keep].sum()), peak=torch.cuda.max_memory_allocated())


def main():
    from clearml import Task

    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing run')
    setup = config()
    if mode == 'smoke':
        bind(dest, dict(config=setup, scores=run(True)))
        return
    check(receipt('smoke')['config'] == setup, 'Smoke drift')
    bind(OUT / 'lock.json', setup)
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.91 Joint odds',
                     auto_connect_frameworks=False, auto_connect_arg_parser=False,
                     auto_resource_monitoring=False, reuse_last_task_id=False)
    expected = {}
    try:
        task.connect(setup)
        report = run(False)
        for name in ('component', 'pooled'):
            for key, stats in report['metrics'].items():
                value = stats[name][0]
                expected[name + '-' + key] = [value]
                task.get_logger().report_scalar(name, key, value, iteration=0)
    finally:
        task.close()
    trace = verify_trace(dict(losses=expected))
    bind(dest, dict(lock=digest(OUT / 'lock.json'), smoke=digest(OUT / 'smoke.json'),
                    scores=report, trace=trace))


if __name__ == '__main__':
    main()
