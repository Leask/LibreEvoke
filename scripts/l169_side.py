"""Swap the side which supplies contextual amplitudes, not the judgments."""

import numpy as np

from l1_encode import check
from l123_run import margins
from l168_gate import contributions


def query_terms(q, pos, keys, hit):
    row, col, left, right = hit
    return contributions(q, pos, keys[:, ::-1], (row, col, right, left))


def changes(base, query, doc, both, ix):
    def win(x):
        return (margins(x, ix) > 0.).all(1)

    before, a, b, after = map(win, (base, query, doc, both))
    code = a.astype(int) * 2 + b.astype(int)
    counts = np.bincount(8 * before.astype(int) + code * 2 + after, minlength=16)
    check(counts.sum() == len(ix), 'Incomplete partition')
    return dict(save_both=int((~before & a & b).sum()),
                harm_both=int((before & ~a & ~b).sum()),
                unique_gain=int((~before & ~a & ~b & after).sum()),
                unique_loss=int((before & a & b & ~after).sum()), counts=counts.tolist())
