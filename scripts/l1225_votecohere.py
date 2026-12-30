"""Whole-episode sign references for shared finite direction rules."""

import numpy as np

from l1_encode import check
from l1223_flipbudget import directions

ARMS = ('full', 'pool', 'masked', 'grid', 'slope')
PILOT = 128
DRAWS = 4096
SEED = 122501


def signs(x):
    return np.where(abs(x) <= 1.e-12, 0., np.sign(x))


def report(target, own, other):
    active = target.any(1)
    check(active.any(), 'No exposures')
    y = target[active]
    total = own.sum(0)
    remove = total - own[active]

    def score(x):
        return float((y * signs(x)).sum() / len(y))

    return dict(fit=score(total), loo=score(remove), transfer=score(other.sum(0)),
                self_only=score(own[active]))


def distribution(y, pred, flip):
    """Apply the same random sign to each prediction row and its labels."""
    total = flip @ pred
    fit = ((flip @ y) * signs(total)).sum(1) / len(y)
    pieces = []
    for i in range(0, len(flip), PILOT):
        s = flip[i:i + PILOT, :, None]
        loo = total[i:i + PILOT, None, :] - s * pred
        pieces.append((s * y * signs(loo)).sum((1, 2)) / len(y))
    return np.column_stack([fit, np.concatenate(pieces)])


def inspect(own, other, seed, draws):
    u = directions()
    kernel = u @ u.T
    target = own['full']
    active = target.any(1)
    y = target[active]
    check(np.allclose(abs(y).sum(1), 1.), 'Episode weights')
    obs = {k: report(target, own[k] @ kernel, other[k] @ kernel) for k in ARMS}
    obs['free'] = report(target, target, other['full'])
    ceiling = abs(y.sum(0)).sum() / len(y)
    check(abs(obs['free']['fit'] - ceiling) < 1.e-12, 'Ceiling')
    check(all(v['fit'] <= ceiling + 1.e-12 for v in obs.values()), 'Bound')
    flip = 2 * np.random.default_rng(seed).integers(2, size=(draws, len(y)), dtype=np.int8) - 1
    saved = dict(flip=flip)
    for k, pred in [('full', y @ kernel), ('free', y)]:
        null = distribution(y, pred, flip)
        saved[k] = null
        row = obs[k]
        for i, field in enumerate(('fit', 'loo')):
            row[field + '_95'] = float(np.quantile(null[:, i], .95))
            row[field + '_tail'] = int((null[:, i] >= row[field] - 1.e-12).sum())
        row['signal'] = bool(row['loo'] > max(row['loo_95'], 0.) + 1.e-12 and row['transfer'] > 1.e-12)
    return dict(exposed=len(y), rows=obs), saved
