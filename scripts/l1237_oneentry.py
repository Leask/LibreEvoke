"""Full enumeration of one new opening on a fixed movement support."""

import numpy as np

from l1_encode import check
from l1211_separate import evidence
from l1228_slotreach import best_permutations

KEYS = ('correction', 'pooled', 'raw')


def openings(step, gap, cap):
    active = step != 0.
    if not active.any():
        return np.zeros_like(active), np.zeros_like(step), np.stack([step, -step])
    pair = best_permutations(step, gap, cap, True)
    feasible = ~active & (cap >= abs(step[active]).min())
    values = np.full_like(step, (pair @ gap).max())
    for j in np.flatnonzero(feasible):
        use = active.copy()
        use[j] = True
        choices = best_permutations(step[use], gap[use], cap[use], False)
        values[j] = (choices @ gap[use]).max()
    return feasible, values, pair


def outcome(levels, legal, values):
    peaks = levels.max(1)
    check((np.diff(levels, axis=2) >= 0.).all(), 'Nested bounds')
    eligible = (peaks[:, 1] < 0.) & (peaks[:, 2] >= 0.)
    widths = legal[eligible].sum(2)
    count = (legal[eligible] & (values[eligible] >= 0.)).sum(2)
    check((count.sum(1) > 0).all(), 'Missing witness')
    chance = 1. - (1. - count / np.maximum(1, widths)).prod(1)
    hits = (peaks >= 0.).sum(0)
    signed, local, extra, free = map(int, hits)
    return dict(hits=hits.tolist(), ties=(peaks == 0.).sum(0).tolist(),
                trials=widths.sum(1).tolist(), useful=count.sum(1).tolist(), random=float(chance.sum()),
                relocation=free - local > local - signed,
                enough=free > local and 2 * (extra - local) >= free - local,
                selective=2 * float(chance.sum()) < extra - local)


def evaluate(data, previous, audit):
    n = len(data['target'])
    w, _, _, h = evidence(data)
    y = np.column_stack([data['target'], -data['target']]).reshape(-1, 1)
    gap = h * y
    base = (w * gap).sum(1).reshape(n, 2)
    loss = (base < 0.).all(1)
    check(np.array_equal(base, previous['margin_base'][:n].reshape(n, 2)), 'Base drift')
    result, saved = {}, dict(loss=loss.astype(float))
    for k in KEYS:
        moves = previous['step_' + k][:n].reshape(n, 2, 64)
        signed = previous['margin_' + k][:n].reshape(n, 2)
        levels = np.zeros((n, 2, 4))
        legal = np.zeros_like(moves, dtype=bool)
        values = np.zeros_like(moves)
        pair = np.zeros((n, 2, 2, 64))
        for i in np.flatnonzero(loss):
            for j in range(2):
                q = 2 * i + j
                wt = w[q]
                unit = 2. ** max(-24, int(np.frexp(wt.max())[1]) - 11)
                cap = np.floor(np.minimum(.25 * wt, np.exp2(np.frexp(wt)[1]) - wt) / unit) * unit
                ok, response, local = openings(moves[i, j], gap[q], cap)
                legal[i, j] = ok
                values[i, j] = base[i, j] + response
                pair[i, j] = local
                levels[i, j] = [base[i, j] + abs(base[i, j] - signed[i, j]),
                                base[i, j] + (local @ gap[q]).max(),
                                values[i, j].max(), audit[i, j, 0]]
        result[k] = outcome(levels[loss], legal[loss], values[loss])
        saved['levels_' + k] = levels
        saved['legal_' + k] = legal.astype(float)
        saved['values_' + k] = values
        saved['pair_' + k] = pair
    return result, saved
