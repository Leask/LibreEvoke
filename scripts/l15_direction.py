"""Post-decision: do residuals push judged pairs in the right direction?"""

from contextlib import chdir
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l13_eval import bootstrap
from l13_scores import SEEDS, SIZE
from l14_rank import predict, verify_training
from l15_scale import residual
from l15_slates import OLD, OUT, panel, receipt
from l15_train import identity


def pairs(ds):
    i, j = np.triu_indices(SIZE, 1)
    i, j = i[i < 10], j[i < 10]
    valid = ds['judged'] & (ds['ids'] >= 0)
    mask = valid[:, i] & valid[:, j]
    grade = ds['gains'][:, i] - ds['gains'][:, j]
    keep = mask & (grade > 0)
    flip = mask & (grade < 0)
    return i, j, keep, flip


def directions(delta, masks):
    """Balance keep/flip within each query; a tied residual gets half."""
    i, j, keep, flip = masks
    sign = np.sign(delta[:, i] - delta[:, j])

    def average(mask):
        return (sign * mask).sum(1) / np.maximum(1, mask.sum(1))

    return .5 + .25 * (average(keep) - average(flip))


def summarize(ds, delta):
    valid = ds['ideal'] > 0
    return dict(mean=float(delta[valid].mean()), ci=bootstrap(ds, delta))


def diagnose(name, states):
    ds = panel(name)
    masks = pairs(ds)
    keep, flip = masks[2:]
    usable = keep.any(1) & flip.any(1) & (ds['ideal'] > 0)
    subset = dict(ds, ideal=usable.astype('f'))
    values = {}
    with chdir(OLD):
        hashes = verify_training()
        scores = [predict(ds, f'S-{s}', hashes) for s in SEEDS]
    values['S'] = np.mean([directions(x.astype('d') - ds['start'], masks) for x in scores], 0)
    for arm in ('XA', 'S-R', 'XA-R', 'XA-P'):
        runs = [directions(residual(ds, arm, s, states), masks) for s in SEEDS]
        values[arm] = np.mean(runs, 0)
    out = {k: summarize(subset, v) for k, v in values.items()}
    for a, b in [('XA', 'S'), ('XA-P', 'XA-R'), ('XA-P', 'XA'), ('XA-R', 'S-R')]:
        out[a + '/' + b] = summarize(subset, values[a] - values[b])
    return dict(n=int(usable.sum()), keep=int(keep[usable].sum()),
                flip=int(flip[usable].sum()), arms=out)


if __name__ == '__main__':
    torch.set_num_threads(1)
    lock = receipt('lock')
    check(lock['config'] == identity() and receipt('audit')['lock'] == digest(OUT / 'lock.json'),
          'Freeze first')
    panels = {k: diagnose(k, lock['states']) for k in ('given', 'eval', 'wands')}
    bind(OUT / 'direction.json', dict(panels=panels, code=digest(Path(__file__)),
                                     audit=digest(OUT / 'audit.json')))
    for name, panel_result in panels.items():
        print(name, panel_result['n'],
              {k: round(v['mean'], 5) for k, v in panel_result['arms'].items()})
