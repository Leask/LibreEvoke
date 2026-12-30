"""Post-fit scale attribution and exact-length permutation controls."""

import numpy as np

from l1_encode import check
from l123_bias import balance

SEED = 19601
REPEATS = 32
ARMS = ('lexical', 'constant', 'residual', 'prior')


def permutations(delta, size, seed):
    check(len(size) == len(delta), 'Stratum shape')
    rng = np.random.default_rng(seed)
    order = np.argsort(size, kind='stable')
    groups = np.split(order, 1 + np.flatnonzero(np.diff(size[order])))
    for _ in range(REPEATS):
        within = np.arange(len(size))
        for ids in groups:
            within[ids] = rng.permutation(ids)
        check(np.array_equal(size, size[within]), 'Length drift')
        yield rng.permutation(delta), delta[within]


def record(scores, index, weights):
    m = scores[index[:, ::2]] - scores[index[:, 1::2]]
    check(np.isfinite(m).all(), 'Missing margin')
    win = (m > 0.).all(1)
    loss = (m < 0.).all(1)
    outcome = np.c_[win, win.astype(int) - loss].astype(float)
    return np.r_[outcome.sum(0), weights @ outcome]


def split(x):
    old, common, relative, new = x
    global_part = .5 * (common - old + new - relative)
    item_part = .5 * (relative - old + new - common)
    check(np.allclose(global_part + item_part, new - old, rtol=0., atol=1.e-10), 'Decomposition')
    return dict(common=global_part.tolist(), item=item_part.tolist())


def panel_table(index, group, score, shuffled):
    mass = balance(group)
    table = np.array([record(score[k], index, mass) for k in ARMS])
    perms = {}
    for key, draws in shuffled.items():
        x = np.array([record(s, index, mass) for s in draws])
        perms[key] = dict(mean=x.mean(0).tolist(), draws=x.tolist(),
                          better=(table[-1] > x).sum(0).tolist())
    return dict(n=len(index), values=dict(zip(ARMS, table.tolist(), strict=True)),
                shares=split(table), controls=perms)
