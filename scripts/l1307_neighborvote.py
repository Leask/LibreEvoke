"""Train one orthogonal message from neighboring query atoms."""

import numpy as np

from l1_encode import check
from l1220_pairnoise import grid
from l1268_coordfit import blocks
from l1289_slotmoment import normalize
from l1301_scorecent import (
    ARMS as PRIOR, FIELDS, PILOT, RIDGE, SEED, design, evaluate as previous, fit,
)

ARMS = ('graph', 'residual', 'human', 'sham', 'raw', 'subtract', 'base')


def messages(ids, v, x):
    """Neither projection nor scaling looks outside the current query."""
    graph = v @ v.transpose(0, 2, 1)
    j = np.arange(64)
    graph[:, j, j] = 0.
    order = np.argsort(ids, axis=1)
    perm = np.take_along_axis(np.roll(order, 32, axis=1), order.argsort(axis=1), axis=1)
    fake = graph[np.arange(len(ids))[:, None, None], perm[:, :, None], perm[:, None, :]]
    signal = np.concatenate([graph @ x, fake @ x], axis=2)
    a = np.concatenate([x, np.ones_like(x[..., :1])], axis=2)
    res = signal - a @ (np.linalg.pinv(a, rcond=1.e-12) @ signal)
    z = normalize(res, 1)[0]
    size = np.sqrt((res ** 2).mean(1, keepdims=True))
    z = np.where(size > 1.e-10, z, 0.)
    check(np.max(abs(a.transpose(0, 2, 1) @ z)) < 1.e-7, 'Projection')
    return z


def features(rows, bank):
    ids, w = rows['qi'], rows['qw'].astype(float)
    x = design(rows, bank)
    z = np.concatenate([messages(ids[ix], v, x[ix]) for ix, v, _ in blocks(ids, w, bank)])
    return x, *np.split(z, 2, axis=2)


def learn(feat, target, counts):
    x, real, sham = feat
    coef = fit(x, target, counts)
    additions = [fit(z, target, counts)[:, 0] for z in (real, sham)]
    joint = fit(np.concatenate([x, real], axis=2), target, counts)
    check(np.allclose(joint[:7], coef, rtol=0., atol=1.e-10), 'Prior changed')
    check(np.allclose(joint[7:, 0], additions[0], rtol=0., atol=1.e-10), 'Correction')
    return np.column_stack([coef[:, 0], coef[:, 1], *additions])


def predict(feat, beta):
    x, real, sham = feat
    return np.stack([z @ b for z, b in zip((x, x, real, sham), beta.T, strict=True)], axis=1)


def reduction(parts, axes, counts):
    ok = counts > 0
    y = axes[ok][:, 0]
    active = parts[np.where(ok)[0]]
    rem = y - active[:, 0]
    z = active[:, 2:]
    power = (y ** 2).sum()
    check(power > 0., 'Empty teacher')
    return ((z * (2. * rem[:, None] - z)).sum((0, 2)) / power).tolist()


def policy(rows, parts):
    r, h, add, placebo = parts.transpose(1, 0, 2)
    ids, w = rows['qi'], rows['qw'].astype(float)
    rays = (r + add, r, h, r + placebo, w, r - add)
    moves = [grid(ids, w, z[..., None])(np.ones(1)) for z in rays]
    step = np.stack([*moves, np.zeros_like(w)], axis=1)
    check((abs(step[:, :-1]).sum(2) == abs(step[:, :1]).sum(2)).all(), 'Motion')
    check((abs(step) <= .25 * w[:, None]).all() and not step.sum(2).any(), 'Capacity')
    after = w[:, None] + step
    check(np.array_equal(after, after.astype('e')) and (after > 0.).all(), 'FP16')
    return step


def evaluate(rows, offsets, step, paired):
    # Same seven positions and bootstrap contrasts, different labels.
    result, bounds, values = previous(rows, offsets, step, paired)
    return dict(zip(ARMS, (result[k] for k in PRIOR), strict=True)), bounds, values


def promote(learned, bounds):
    g = learned['graph']
    controls = ('residual', 'human', 'sham', 'base')
    return (all(lo > 0. for lo, _ in bounds)
            and all(g['ndcg'] > learned[k]['ndcg'] for k in ('raw', 'subtract'))
            and all(g['accuracy'] >= learned[k]['accuracy'] for k in controls)
            and all(g['wins'] > learned[k]['wins'] for k in controls)
            and g['net'] > learned['base']['net'] and g['private'] >= learned['base']['private'])
