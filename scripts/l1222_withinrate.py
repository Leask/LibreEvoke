"""Separate within-frequency order from changing the learned coefficients."""

import numpy as np

from l1_encode import check
from l1216_companions import score, transfer


def variants(ids, phi):
    z = phi[:, :, 2]
    mean, reverse = z.copy(), z.copy()
    for i, (atoms, f) in enumerate(zip(ids, phi, strict=True)):
        order = np.lexsort((atoms, f[:, 2], f[:, 1]))
        split = np.flatnonzero(np.diff(f[order, 1])) + 1
        for ix in np.split(order, split):
            if len(ix) > 1:
                mean[i, ix] = z[i, ix].mean()
                reverse[i, ix] = z[i, ix[::-1]]
    return dict(full=z, mean=mean, reverse=reverse, drop=np.zeros_like(z))


def summary(a, b):
    before = (a > 0).reshape(-1, 2).all(1)
    after = (b > 0).reshape(-1, 2).all(1)
    net = before.astype(int) - (a < 0).reshape(-1, 2).all(1)
    new = after.astype(int) - (b < 0).reshape(-1, 2).all(1)
    return dict(margins=int((a != b).sum()), signs=int((np.sign(a) != np.sign(b)).sum()),
                repaired=int((~before & after).sum()), lost=int((before & ~after).sum()),
                changes=int((net != new).sum()))


def analyze(data, phi, beta):
    ids, w = data['qi'], data['qw'].astype(float)
    steps, altered = dict(base=np.zeros_like(w)), {}
    for k, col in variants(ids, phi).items():
        features = phi.copy()
        features[:, :, 2] = col
        priorities = features @ beta
        steps[k] = np.stack([transfer(*r)[0] for r in zip(ids, w, priorities, strict=True)])
        altered[k] = int((col != phi[:, :, 2]).sum())
    scores, saved = score(data, steps)
    effects = {}
    for k, move in steps.items():
        if k in ('base', 'full'):
            continue
        check(np.array_equal(abs(move).sum(1), abs(steps['full']).sum(1)), 'Movement')
        check(np.array_equal(w + move, (w + move).astype('e')), 'FP16')
        diff = move != steps['full']
        effects[k] = dict(slots=int(diff.sum()), queries=int(diff.any(1).sum()), features=altered[k],
                          **summary(saved['margin_full'], saved['margin_' + k]))
    main = scores['full']
    gate = {k: main['wins'] > scores[k]['wins'] and main['net'] > scores[k]['net'] for k in ('mean', 'reverse')}
    gate['retention'] = main['private'] >= scores['base']['private']
    return dict(scores=scores, effects=effects, gate=gate, passed=all(gate.values())), saved
