"""Replay fixed one-slot decisions and bound protected assignment."""

import numpy as np

from l1_encode import check
from l1211_separate import evidence
from l1216_companions import transfer
from l1238_opensignal import geometry
from l1239_headplace import ARMS

BOUNDS = ('class', 'largest', 'any', 'protected')
FLOOR = 5


def changes(ids, w, picks, gap):
    raw = transfer(ids, w, w)[0]
    cap, bins = geometry(w, raw)
    active = np.flatnonzero(raw)
    active = active[np.lexsort((ids[active], -abs(raw[active])))]
    slots = np.flatnonzero(bins)
    legal = abs(raw[active, None]) <= cap[slots]
    check((bins[picks] > 0).all(), 'Selection')
    donor = active[legal.argmax(0)]
    which = np.searchsorted(slots, picks)
    step = np.tile(raw, (len(ARMS), 1))
    step[np.arange(len(ARMS)), picks] = raw[donor[which]]
    step[np.arange(len(ARMS)), donor[which]] = 0.
    check((abs(step) <= cap).all() and (np.sort(step) == np.sort(raw)).all(), 'Budget')
    check(np.array_equal(w + step, (w + step).astype('e')) and (w + step > 0.).all(), 'FP16')

    base = gap @ w
    start = gap @ (w + raw)
    values = start[:, None, None] + raw[active][None, :, None] * (
        gap[:, None, slots] - gap[:, active, None])
    best = values[:, legal.argmax(0), np.arange(len(slots))].T
    chosen = best[which]
    check(np.array_equal((w + step) @ gap.T, chosen), 'Physical replay')
    matched = bins[slots][None, :] == bins[picks, None]
    check((~matched | (donor[None, :] == donor[which, None])).all(), 'Donor changed')
    events = np.column_stack([best[:, 0] > 0., best[:, 0] < 0., (best[:, 1:] > 0.).sum(1)])
    null = (matched @ events) / matched.sum(1, keepdims=True)
    safe = legal & ((start[1:, None, None] <= 0.) | (values[1:] > 0.)).all(0)
    bounds = [best[matched[ARMS.index('heaviest')], 0], best[:, 0], values[0, legal], values[0, safe]]
    high = np.array([v.max(initial=start[0]) for v in bounds])
    low = np.array([v.min(initial=start[0]) for v in bounds])
    check((np.diff(high[:3]) >= 0.).all() and high[3] <= high[2], 'Nested')
    return step, np.vstack([base, start, chosen]), null, high, low


def report(m, null, high, low):
    def joint(v):
        return v.reshape(-1, 2, v.shape[1]).prod(1).sum(0)

    def summary(w, l, p):
        return dict(w=float(w), l=float(l), net=float(w - l), private=float(p))

    wins = (m[:, :, 0] > 0.).reshape(-1, 2, m.shape[1]).all(1)
    losses = (m[:, :, 0] < 0.).reshape(-1, 2, m.shape[1]).all(1)
    private = (m[:, :, 1:] > 0.).sum((0, 2))
    actual = {}
    for j, k in enumerate(('base', 'raw', *ARMS)):
        stats = summary(wins[:, j].sum(), losses[:, j].sum(), private[j])
        stats.update(repair=int((wins[:, j] & ~wins[:, 1]).sum()), lost=int((~wins[:, j] & wins[:, 1]).sum()),
                     rescue=int((~losses[:, j] & losses[:, 1]).sum()), harm=int((losses[:, j] & ~losses[:, 1]).sum()))
        actual[k] = stats
    a, b, c = joint(null[:, :, 0]), joint(null[:, :, 1]), null[:, :, 2].sum(0)
    matched = {k: summary(a[j], b[j], c[j]) for j, k in enumerate(ARMS)}
    room = {}
    for j, k in enumerate(BOUNDS):
        hi = high[:, j].reshape(-1, 2)
        lo = low[:, j].reshape(-1, 2)
        room[k] = dict(repair=int(((hi > 0.).all(1) & ~wins[:, 1]).sum()),
                       rescue=int(((hi >= 0.).any(1) & losses[:, 1]).sum()),
                       lost=int(((lo <= 0.).any(1) & wins[:, 1]).sum()),
                       harm=int(((lo < 0.).all(1) & ~losses[:, 1]).sum()))
    return dict(actual=actual, matched=matched, room=room)


def evaluate(data, picks):
    w, ids, other, main = evidence(data)
    y = np.column_stack([data['target'], -data['target']]).reshape(-1, 1)
    gap = np.concatenate([(main * y)[:, None, :], other * data['labels'][:, :, None]], axis=1)
    rows = [changes(*row) for row in zip(ids, w, picks, gap, strict=True)]
    arrays = [np.stack(v) for v in zip(*rows, strict=True)]
    keys = ('step', 'margin', 'null', 'high', 'low')
    saved = {k: v.reshape(len(w) // 2, 2, -1) for k, v in zip(keys, arrays, strict=True)}
    return report(*arrays[1:]), saved
