"""Frozen top-ten neighbourhoods. No model or filesystem dependency."""

import numpy as np
from scipy.stats import rankdata

from l2_metrics import GAIN, delta, one


def edges(z, y):
    """Teacher-blind candidates in original unordered pair order."""
    if (z.ndim != 1 or z.shape != y.shape or not np.isfinite(z).all()
            or not len(z) or y.dtype.kind not in 'iu' or not np.isin(y, np.arange(4)).all()):
        raise ValueError('Invalid frozen list')
    i, j = np.triu_indices(len(z), 1)
    strict = y[i] != y[j]
    ties = int((strict & (z[i] == z[j])).sum())
    rank = rankdata(-z)
    eligible = strict & (rank[i] != rank[j]) & (np.abs(rank[i] - rank[j]) <= 3.)
    i, j = i[eligible], j[eligible]
    order = y[i] > y[j]
    hi, lo = np.where(order, i, j), np.where(order, j, i)
    discount = 1. / np.log2(2. + np.arange(len(z)))
    discount[10:] = 0.
    gain = GAIN[y]
    ideal = np.sort(gain)[::-1] @ discount
    if not len(hi):
        return hi, lo, np.empty(0), ties
    # Exchanging scores across ties changes only the two exchanged gains.
    left = rankdata(-z, method='min').astype(np.intp) - 1
    right = rankdata(-z, method='max').astype(np.intp)
    cdf = np.r_[0., discount.cumsum()]
    expected = (cdf[right] - cdf[left]) / (right - left)
    w = (gain[hi] - gain[lo]) * abs(expected[hi] - expected[lo]) / ideal
    keep = w > 0.
    return hi[keep], lo[keep], w[keep], ties


def trade(z, y, alt, hi, lo, weight):
    error = z[hi] < z[lo]
    direction = np.sign(alt[hi] - alt[lo])
    mass = weight / weight.sum()
    repair = mass @ (error & (direction > 0))
    damage = mass @ (~error & (direction < 0))
    cond = repair / mass[error].sum() if error.any() else np.nan
    pick = int(np.argmax(weight))
    i, j = hi[pick], lo[pick]
    swap = 0.
    if direction[pick] * (z[i] - z[j]) < 0:
        changed = z.copy()
        changed[i], changed[j] = z[j], z[i]
        swap = one(changed, y)[0] - one(z, y)[0]
        if not np.isclose(swap, weight[pick] * direction[pick], rtol=0., atol=1.e-12):
            raise ValueError('Single-swap identity')
    return repair, damage, mass @ (direction == 0), cond, swap


def measure(ref, others, grade, sizes):
    if (not {'teacher', 'blank'} <= set(others) or np.any(sizes <= 0)
            or ref.shape != (int(sizes.sum()),) or grade.shape != ref.shape
            or any(v.shape != ref.shape or not np.isfinite(v).all() for v in others.values())):
        raise ValueError('Panel mismatch')
    n, ties = len(sizes), 0
    panels = {k: np.zeros((n, 5)) for k in others}
    chosen = np.zeros(n, dtype=bool)
    rows = []
    for ix, (b, count) in enumerate(zip(sizes.cumsum(), sizes)):
        a = b - count
        span = slice(a, b)
        z, y = ref[span], grade[span]
        hi, lo, weight, tied = edges(z, y)
        ties += tied
        if not len(hi):
            continue
        chosen[ix] = True
        rows.extend((ix, a + i, a + j, w) for i, j, w in zip(hi, lo, weight))
        for k, scores in others.items():
            panels[k][ix] = trade(z, y, scores[span], hi, lo, weight)
    valid = chosen & np.isfinite(panels['teacher'][:, 3])
    if not valid.any():
        raise ValueError('No repairable errors')
    t, blank = panels['teacher'], panels['blank']
    gaps = delta(t[valid, 3], blank[valid, 3])
    report = {}
    for name, data in panels.items():
        good, bad, undecided = data[chosen, :3].T
        swap = data[:, 4]
        report[name] = dict(
            repair=float(good.mean()), damage=float(bad.mean()), tie=float(undecided.mean()),
            net=delta(good, bad), conditional=float(data[valid, 3].mean()),
            single_swap=delta(swap, np.zeros_like(swap)))
    receipt = dict(lists=n, eligible=int(chosen.sum()), error_lists=int(valid.sum()),
                   pairs=len(rows), strict_frozen_ties=ties, teacher_vs_blank=gaps,
                   local_gate=bool(valid.sum() >= 128 and gaps['ci'][0] > 0.), metrics=report)
    return receipt, np.array(rows)
