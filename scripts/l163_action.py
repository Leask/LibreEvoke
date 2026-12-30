"""Measure the opportunity set; never fit a student on held outcomes."""

import numpy as np

from l1_encode import check
from l162_prune import TRIPLES


def masks(freq, seen, signal):
    total = freq[TRIPLES].sum(1)
    choices = TRIPLES[10 * total >= 9 * total.max()]
    saving = freq[choices].sum(1)
    present = np.zeros((len(choices), 16), bool)
    present[np.arange(len(choices))[:, None], choices] = True
    changed = present != present[saving.argmax()]
    seen_ok = ~changed[:, ~seen].any(1)
    signal_ok = ~changed[:, ~signal].any(1)
    check(signal_ok.any() and not np.any(signal_ok & ~seen_ok), 'Inconsistent support')
    return choices, saving, dict(all=np.ones(len(saving), bool), seen=seen_ok, signal=signal_ok)


def select(u, saving):
    return int(np.argmax(np.where(u == u.max(), saving, -1)))


def envelopes(m, legal):
    out = {}
    for k, keep in legal.items():
        v = m[:, keep]
        out[k] = np.stack([v.min(1), v.max(1)], axis=1)
    return out


def summarize(v, ref, group):
    check(v.shape == ref.shape + (2,), 'Bounds')
    low = (v[:, :, 0] > 0.).all(1)
    high = (v[:, :, 1] > 0.).all(1)
    base = (ref > 0.).all(1)
    check(not (low & ~base).any() and not (base & ~high).any(), 'Outside envelope')
    _, inv, n = np.unique(group, return_inverse=True, return_counts=True)
    movable = high & ~low
    return dict(lower=int(low.sum()), upper=int(high.sum()), base=int(base.sum()),
                side_changes=int(((v[:, :, 0] <= 0.) & (v[:, :, 1] > 0.)).sum()),
                can_gain=int((high & ~base).sum()), can_lose=int((~low & base).sum()),
                components=int(len(np.unique(group[movable]))),
                mean_ceiling=float((np.bincount(inv, high) / n).mean()),
                mean_floor=float((np.bincount(inv, low) / n).mean()))
