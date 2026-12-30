"""Conditional ceilings within an already chosen set of active slots."""

import numpy as np

from l1_encode import check
from l1211_separate import evidence
from l1228_slotreach import best_permutations
from l1229_contrastmap import ARMS

METHODS = ('prior', *ARMS)
LEVELS = ('observed', 'sign', 'chosen', 'free')


def rearrange(w, step, gap):
    unit = 2. ** max(-24, int(np.frexp(w.max())[1]) - 11)
    cap = np.floor(np.minimum(.25 * w, np.exp2(np.frexp(w)[1]) - w) / unit) * unit
    moves = best_permutations(step, gap, cap, True)
    check(((moves != 0.) == (step != 0.)).all(), 'Support')
    check(np.array_equal(np.sort(moves), np.sort(np.stack([step, -step]))), 'Amounts')
    check((abs(moves) <= cap).all() and not (moves % unit).any(), 'Capacity')
    after = w + moves
    check((after > 0.).all() and np.array_equal(after, after.astype('e')), 'FP16')
    return moves


def count(m, before):
    win = (m > 0.).all(1)
    lost = (m < 0.).all(1)
    return dict(wins=int(win.sum()), net=int(win.sum() - lost.sum()),
                repairs=int((~before & win).sum()), loss=int((before & ~win).sum()))


def better(scores):
    truth = scores['full']['chosen']
    return all(truth[k] > row['chosen'][k] for arm, row in scores.items()
               if arm != 'full' for k in ('wins', 'net'))


def evaluate(data, steps, ref):
    w, _, _, gap = evidence(data)
    gap *= np.column_stack([data['target'], -data['target']]).reshape(-1, 1)
    base = (gap * w).sum(1)
    before = (base > 0.).reshape(-1, 2).all(1)
    scores, saved = {}, {}
    for k in METHODS:
        step = steps[k]
        same = (np.sort(step) == np.sort(steps['prior'])).all(1)
        opposite = (np.sort(step) == np.sort(-steps['prior'])).all(1)
        check((same | opposite).all(), 'Frozen multiset')
        moves = np.stack([rearrange(*t) for t in zip(w, step, gap, strict=True)])
        delta = (step * gap).sum(1)
        best = (gap[:, None, :] * (w[:, None, :] + moves)).sum(2).max(1)
        margins = np.stack([base + delta, base + abs(delta), best, ref[:, :, 2].ravel()], axis=1)
        check((np.diff(margins) >= 0.).all(), 'Nested')
        matrix = margins.reshape(-1, 2, 4)
        if k in ('prior', 'local'):
            check(np.array_equal(matrix[:, :, 2], ref[:, :, 1]), 'Same support ceiling')
        chosen = (matrix[:, :, 2] > 0.).all(1)
        old = (ref[:, :, 1] > 0.).all(1)
        row = {key: count(matrix[:, :, i], before) for i, key in enumerate(LEVELS)}
        row.update(new=int((chosen & ~old).sum()), missing=int((old & ~chosen).sum()))
        scores[k] = row
        saved['moves_' + k] = moves.reshape(-1, 2, 2, 64)
        saved['scores_' + k] = matrix
    return dict(scores=scores, passed=better(scores)), saved
