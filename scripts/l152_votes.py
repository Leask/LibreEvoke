"""Preserve each document's trained lexical mass across eight subsets."""

from itertools import permutations

import numpy as np

from l1_encode import check

NAMES = ('prior', 'position', 'shape', 'no_field', 'field', 'no_shape', 'no_position', 'learned')


def subsets(doc, weight, role, coef):
    check((weight > 0.).all() and (coef > 0.).all(), 'Invalid weight')
    votes = coef[role]
    mass = np.bincount(doc, weight)
    total = np.column_stack([np.bincount(doc, weight * x) for x in votes.T])
    mean = total[doc] / mass[doc, None]
    for mask, name in enumerate(NAMES):
        use = (mask & np.array([1, 2, 4])) > 0
        x = np.where(use, votes, mean).mean(1)
        check(np.allclose(np.bincount(doc, x * weight), total.mean(1),
                          atol=1.e-10, rtol=1.e-12), 'Lost mass')
        yield name, x


def credit(out):
    value = [out[k] for k in NAMES]
    z = np.zeros(3)
    for order in permutations(range(3)):
        prev = 0
        for i in order:
            new = prev | (1 << i)
            z[i] += value[new] - value[prev]
            prev = new
    z /= 6.
    check(np.isclose(z.sum(), value[-1] - value[0]), 'Incomplete allocation')
    return dict(zip(('position', 'shape', 'field'), z.tolist()))
