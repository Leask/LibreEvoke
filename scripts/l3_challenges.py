"""Pre-specified L3 development challenges. No labels for unjudged rivals."""

from typing import NamedTuple

import numpy as np


class Challenges(NamedTuple):
    positives: np.ndarray
    change: np.ndarray
    human: np.ndarray
    unjudged: np.ndarray
    protect: np.ndarray


def credit(scores, positions, k, *, sparse):
    """Per-positive contribution: tie-averaged nDCG@10 or Recall@100."""
    at = scores[positions]
    greater = np.array([np.count_nonzero(scores > x) for x in at])
    ties = np.array([np.count_nonzero(scores == x) for x in at])
    weight = np.ones(k) if k == 100 else 1. / np.log2(np.arange(2., 12.))
    norm = len(at) if k == 100 else weight[:len(at)].sum()
    c = np.r_[0., weight.cumsum()]
    v = (c[(greater + ties).clip(max=k)] - c[greater.clip(max=k)]) / (ties * norm)
    if sparse:
        v[at <= 0.] = 0.
    return v


def boundary(teacher, token, ids, grades, k):
    """Separate reciprocal strict crossings from original judged wins."""
    if (k not in (10, 100) or teacher.ndim != 1 or teacher.shape != token.shape
            or len(token) < k or not np.isfinite(teacher).all() or not np.isfinite(token).all()
            or token.min() < 0. or ids.dtype.kind not in 'iu' or ids.ndim != 1
            or ids.shape != grades.shape or set(grades) != {1, 3}
            or ids.min() < 0 or ids.max() >= len(token) or len(set(ids)) != len(ids)):
        raise ValueError('Expected one full FIT topic')
    pos, neg = ids[grades == 3], ids[grades == 1]
    change = credit(teacher, pos, k, sparse=False) - credit(token, pos, k, sparse=True)
    floor = np.partition(token, -k)[-k]
    eligible = (token >= floor) & (token > 0.)
    eligible[pos] = False
    candidates = np.flatnonzero(eligible)
    judged = set(neg)
    human, unknown, protect = [], [], []
    for p, gap in zip(pos, change, strict=True):
        protect.extend((p, n) for n in neg if token[p] - token[n] > 1.e-10)
        if gap <= 1.e-12:
            continue
        flip = ((teacher[p] - teacher[candidates] > 1.e-10)
                & (token[candidates] - token[p] > 1.e-10))
        for rival in candidates[flip]:
            (human if rival in judged else unknown).append((p, rival))

    def pairs(items):
        return np.array(items, dtype=np.int64).reshape(-1, 2)

    return Challenges(pos, change, pairs(human), pairs(unknown), pairs(protect))
