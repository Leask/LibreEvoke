"""Bound what missing source output columns could prevent on TRAIN."""

import numpy as np

from l1_encode import check
from l1202_crosscodes import unpack
from l1211_separate import evidence
from l1228_slotreach import best_permutations
from l1230_chosenreach import count

THRESHOLDS = (1, 4)
LEVELS = ('floor', 'replay', 'oracle')


def exposure(source):
    doc = unpack(source['di'], source['dw'])
    diff = doc[::10] - doc[1::10]
    diff.eliminate_zeros()
    return diff.getnnz(axis=0)


def bounded(w, step, h, seen):
    unit = 2. ** max(-24, int(np.frexp(w.max())[1]) - 11)
    cap = np.floor(np.minimum(.25 * w, np.exp2(np.frexp(w)[1]) - w) / unit) * unit
    parts = np.stack([h * seen, h * ~seen])
    moves = np.stack([best_permutations(step, v, cap, False) for v in parts])
    check((abs(moves) <= cap).all() and not (moves % unit).any(), 'Caps')
    check((np.sort(moves) == np.sort(np.stack([step, -step]))).all(), 'Multiset')
    after = w + moves
    check((after > 0.).all() and np.array_equal(after, after.astype('e')), 'FP16')
    scores = (parts[:, None, :] * moves).sum(2)
    known, absent = scores.max(1)
    check(known >= 0. and absent >= 0., 'Symmetry')
    chosen = moves[0, scores[0].argmax()]
    return moves, np.array([known - absent, (chosen * h).sum()])


def evaluate(source, target, step, reference):
    w, ids, _, gap = evidence(target)
    gap *= np.column_stack([target['target'], -target['target']]).reshape(-1, 1)
    base = (w * gap).sum(1)
    before = (base > 0.).reshape(-1, 2).all(1)
    exposure_at = exposure(source)[ids]
    saved = dict(exposure=exposure_at.reshape(-1, 2, 64).astype(np.int64))
    history = {}
    for threshold in THRESHOLDS:
        seen = exposure_at >= threshold
        pairs = zip(w, step, gap, seen, strict=True)
        moves, gains = zip(*(bounded(*row) for row in pairs), strict=True)
        scores = base[:, None] + np.stack(gains)
        rows = np.column_stack([scores, reference.ravel()]).reshape(-1, 2, 3)
        check((np.diff(rows) >= 0.).all(), 'Certificate')
        info = {k: count(rows[:, :, i], before) for i, k in enumerate(LEVELS)}
        info.update(slots=int(seen.size), unseen=int((~seen).sum()),
                    active=int((gap != 0.).sum()), missing=int(((gap != 0.) & ~seen).sum()))
        key = str(threshold)
        history[key] = info
        saved['moves_' + key] = np.stack(moves).reshape(-1, 2, 2, 2, 64)
        saved['scores_' + key] = rows
    head = history['1']
    keep = 2 * head['floor']['repairs'] > head['oracle']['repairs']
    return dict(history=history, majority=keep), saved
