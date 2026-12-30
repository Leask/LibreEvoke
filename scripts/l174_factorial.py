"""Matched two-factor contrasts on strict held preferences."""

import numpy as np

from l1_encode import check
from l123_bias import balance


def effects(values, groups):
    check(values.shape == (4, len(groups)) and len(groups), 'Factorial axes')
    a, b, c, d = values.astype(int)
    x = np.stack([b - a, d - c, c - a, d - b, d - c - b + a])
    check(np.array_equal(x[1] - x[0], x[3] - x[2]), 'Interaction')
    return dict(delta=x.sum(1).tolist(), macro=(x @ balance(groups)).tolist(),
                new=int(((a == 0) & (b == 0) & (c == 0) & (d == 1)).sum()),
                lost=int(((a == 1) & (b == 1) & (c == 1) & (d == 0)).sum()))


def contrast(scores, ix, groups):
    keys = ('document', 'ties', 'replay', 'learned')
    z = np.asarray([scores[k][ix] for k in keys])
    check(np.isfinite(z).all(), 'Missing judgment')
    m = z[:, :, ::2] - z[:, :, 1::2]
    won, lost = (m > 0.).all(2), (m < 0.).all(2)
    return dict(win=effects(won, groups), net=effects(won.astype(int) - lost, groups))
