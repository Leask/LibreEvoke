"""Post-decision: match FIT inversion counts and split order vs occupancy."""

from contextlib import chdir
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l13_eval import bootstrap, compare
from l13_scores import D, SEEDS, order, unchanged
from l15_scale import rms
from l15_slates import DATA, OUT, receipt
from l16_eval import corrections as previous, quality
from l17_eval import corrections
from l17_train import PAIRS, SHIFT, config
from l17_utility import I, J

LEFT, RIGHT = I[I < 10], J[I < 10]


def count(b, r, ids):
    inv = np.argsort(order(b + r, ids), axis=1)
    return int((inv[:, LEFT] > inv[:, RIGHT]).sum())


def match(b, r, target):
    """Each initially top-ten pair can invert only once as scale grows."""
    margin = b[:, LEFT] - b[:, RIGHT]
    speed = r[:, RIGHT] - r[:, LEFT]
    roots = margin[speed > 0] / speed[speed > 0]
    check(0 < target < len(roots) and roots.min() >= 0., 'No matching scale')
    roots.partition((target - 1, target))
    return float((roots[target - 1] + roots[target]) / 2.)


def calibration(lock):
    with chdir(SHIFT):
        path = DATA / 'fit.npz'
        check(digest(path) == receipt('data')['sha']['fit'], 'FIT binding')
        with np.load(path) as z:
            ds = dict(z)
        check('gains' not in ds and 'judged' not in ds, 'Must be blind')
    b, ids = ds['start'].astype('d'), ds['ids']
    plans = []
    for i, seed in enumerate(SEEDS):
        with chdir(PAIRS):
            old = receipt('lock')
            effects = {arm: previous(ds, arm, seed, i, old)[1] for arm in ('XA', 'D')}
        effects.update({arm: corrections(ds, arm, seed, lock) for arm in lock['arms']})
        target = count(b, effects['XA'], ids)
        factors = {}
        for arm, r in effects.items():
            check(abs(rms(r) - lock['config']['rms'][i]) < 1.e-6, 'RMS mismatch')
            scale = 1. if arm == 'XA' else match(b, r, target)
            actual = count(b, r * scale, ids)
            check(abs(actual - target) <= 5, 'Too many ties')
            factors[arm] = dict(scale=scale, initial=count(b, r, ids), actual=actual)
        factor = lock['factors'][f'GO-X-{seed}']
        retain = 1. - factor * lock['slopes'][f'GO-{seed}']
        check(retain > 0., 'Score inversion')
        equivalent = factor / (retain * lock['factors'][f'GO-{seed}'])
        plans.append(dict(arms=factors, seed=seed, equivalent=equivalent, target=target))
    return plans


def split(ds, rank):
    """Average the two possible orders of changing judged slots and occupant order."""
    y, known = ds['gains'], ds['judged']
    after = np.take_along_axis(y, rank, 1)
    slots = np.take_along_axis(known, rank, 1)
    check(not y[~known].any(), 'Nonzero unknown')
    positions = np.zeros_like(y)
    positions[slots] = y[known]
    permutation = np.zeros_like(y)
    permutation[known] = after[slots]
    scale = np.maximum(ds['ideal'], 1.e-10)
    ordering = ((permutation - y) + (after - positions)) @ D / (2 * scale)
    occupancy = ((positions - y) + (after - permutation)) @ D / (2 * scale)
    return np.stack([ordering, occupancy], 1)


def review(name, panel, plans):
    path = DATA / (name + '-predictions.npz')
    check(digest(path) == panel['sha'], 'Rank drift')
    with np.load(path) as z:
        ds = dict(z)
    b, ids = ds['start'].astype('d'), ds['ids']
    valid = ds['ideal'] > 0
    ds.update(keys=np.arange(len(b)), domains=np.repeat(name, len(b)))
    base = quality(ds, unchanged(ds))
    for i, plan in enumerate(plans):
        new = b + ds['residual_GO-X'][i]
        equivalent = b + ds['residual_GO'][i] * plan['equivalent']
        check(np.array_equal(order(new, ids), order(equivalent, ids)), 'Nonlinear change')
    out, values = {}, {}
    for arm, row in panel['rows'].items():
        r = ds['residual_' + arm]
        ranks = [order(b + v, ids) for v in r]
        avg = np.mean([quality(ds, t) for t in ranks], 0)
        check(np.allclose(row['quality'], avg[valid].mean(0), atol=1.e-10, rtol=0.), 'Replay')
        parts = np.mean([split(ds, t) for t in ranks], 0)
        check(np.allclose(parts.sum(1), (avg - base)[:, 0], atol=1.e-9), 'Attribution')
        result = dict(parts=parts[valid].mean(0).tolist(), order_ci=bootstrap(ds, parts[:, 0]))
        out[arm] = result
        if arm == 'GO-X':
            continue
        scaled = [v * p['arms'][arm]['scale'] for v, p in zip(r, plans, strict=True)]
        changed = [order(b + v, ids) for v in scaled]
        values[arm] = np.mean([quality(ds, t) for t in changed], 0)
        result.update(delta=compare(ds, values[arm], base),
                      moves=float(np.mean([count(b, v, ids) for v in scaled]) / len(b)),
                      scaled_parts=np.mean([split(ds, t)[valid] for t in changed],
                                           axis=(0, 1)).tolist())
    return dict(rows=out, go_xa=compare(ds, values['GO'], values['XA']))


if __name__ == '__main__':
    torch.set_num_threads(1)
    lock, audit = receipt('lock'), receipt('audit')
    check(config() == lock['config'] and audit['lock'] == digest(OUT / 'lock.json'), 'Freeze')
    plans = calibration(lock)
    result = dict(code=digest(Path(__file__)), audit=digest(OUT / 'audit.json'), plans=plans)
    bind(OUT / 'calibration.json', result)
    panels = {k: review(k, p, plans) for k, p in audit['panels'].items()}
    bind(OUT / 'review.json', dict(**result, panels=panels))
    print('Replayed', sum(len(v['rows']) for v in panels.values()))
