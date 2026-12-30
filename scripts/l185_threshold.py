"""Distinguish a wrong contrast from a correct but insufficient one."""

import numpy as np

from l1_encode import check
from l123_bias import balance
from l159_axes import split


def state(x):
    check(x.shape[1] == 2 and np.isfinite(x).all(), 'Margins')
    c = x.sum(1) / 2.
    b = np.abs(x[:, 0] - x[:, 1]) / 2.
    good, bad = (x > 0.).all(1), (x < 0.).all(1)
    check(np.array_equal(c > b, good) and np.array_equal(c < -b, bad), 'Boundary')
    return np.where(bad, 0, np.where(good, 3, 1 + (c > 0.).astype(int)))


def matrix(a, b, n=4):
    return np.bincount(a * n + b, minlength=n * n).reshape(n, n)


def analyze(old, new, teacher, group):
    a, z, t = map(state, (old, new, teacher))
    w = balance(group)
    transition = matrix(a, z)
    swaps = split(old, new)
    attr = {k: dict(pooled=v.sum(0).tolist(), component=(w @ v).tolist())
            for k, v in swaps.items()}
    change = (z == 3).astype(int) - (a == 3)
    net = change - (z == 0).astype(int) + (a == 0)
    check(np.array_equal(swaps['total'], np.c_[change, net]), 'Counts')
    status = (a == 3).astype(int) * 2 + (t == 3).astype(int)
    layers = matrix(status, (change + 1).astype(int))
    check(layers[:, 3].sum() == 0, 'Outcome')
    before, after, truth = [np.sign(x.sum(1)).astype(int) for x in (old, new, teacher)]
    disagreement = []
    for left, right in [(-1, 1), (1, -1)]:
        take = (before == left) & (truth == right)
        disagreement.append(np.bincount(1 + after[take], minlength=3).tolist())
    return dict(transitions=transition.tolist(), teacher=layers[:, :3].tolist(),
                sign=disagreement, attr=attr,
                ties=[int((v == 0).sum()) for v in (before, after, truth)])
