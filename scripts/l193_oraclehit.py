"""Measure the ranking effect of knowing support before learning it."""

import numpy as np

from l1_encode import check
from l123_bias import balance
from l188_corners import outcomes, partition


def center(part, sem):
    check((part >= 0.).all() and (part <= sem + 1.e-10).all(), 'Invalid part')
    total = sem.sum(1, keepdims=True)
    ratio = part.sum(1, keepdims=True) / np.where(total > 0., total, 1.)
    shift = .25 * (part - sem * ratio)
    check(np.all(np.abs(shift) <= .25 * sem + 1.e-10), 'Movement bound')
    check(np.max(np.abs(shift.sum(1))) < 1.e-9, 'Conservation')
    return shift


def profiles(rows, signals, sem):
    # Feeding unit correlation and normalization returns original impact
    # as the change. Ignore the shared-vs-residual split for this replay.
    ones = np.ones(len(sem))
    parts, counts, masses = partition(rows, signals, ones, ones)
    x = parts.sum(2)
    check(np.allclose(x, sem[rows], rtol=1.e-6, atol=1.e-6), 'Semantic replay')
    one = parts[:, :, 0]
    moves = dict(one=center(one, x), query=center(one + parts[:, :, 1], x),
                 item=center(one + parts[:, :, 2], x))
    return counts, masses, moves


def audit(rows, signals, sem, base, db, reverse):
    counts, masses, moves = profiles(rows, signals, sem)
    blocks = db['block'][rows[:, 0]]
    group = db['group'][rows[:, 0]]
    check((db['block'][rows] == blocks[:, None]).all(), 'Block')
    ref = base[rows]
    old = outcomes(ref, reverse)
    comparisons = {'lexical': old}
    for arm, shift in moves.items():
        comparisons[arm] = outcomes(ref + shift, reverse)
        comparisons['minus_' + arm] = outcomes(ref - shift, reverse)
    scopes = dict(all=np.ones(len(rows), bool), outside=blocks != 0)
    scopes.update({str(k): blocks == k for k in np.unique(blocks)})
    out = {}
    for tag, subset in scopes.items():
        w = balance(group[subset])
        arms = {}
        for key, score in comparisons.items():
            used = score[subset]
            diff = used - old[subset]
            arms[key] = dict(total=used.sum(0).tolist(), macro=(w @ used).tolist(),
                             saved=int((diff[:, 0] > 0).sum()), lost=int((diff[:, 0] < 0).sum()),
                             changed=int((diff != 0).any(1).sum()))
        moved = {k: int((np.abs(v[subset]).sum(1) > 1.e-10).sum()) for k, v in moves.items()}
        out[tag] = dict(n=int(subset.sum()), arms=arms, moved=moved)
    return dict(atoms=counts.tolist(), mass=masses.tolist(), scopes=out)
