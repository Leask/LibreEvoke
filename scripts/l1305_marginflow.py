"""Account separately for perturbations, strict flips and graded prefixes."""

import numpy as np

from l1_encode import check
from l1220_pairnoise import grid
from l1246_intervene import lists, metrics
from l1299_topcross import GAIN
from l1304_slotprice import ARMS, PILOT

FIELDS = ('all', 'exposed', 'missed', 'repair', 'loss', 'up', 'down')
SEED = 130501


def radius(ids, w, z):
    if not len(z):
        return np.empty(0)
    order = grid(np.broadcast_to(ids, z.shape), np.broadcast_to(w, z.shape), z[:, :, None])
    return (z * order(np.ones(1))).sum(1)


def eligible(margin, bound):
    return np.where(margin > 0., margin <= bound, margin + bound > 0.)


def prefixes(scores, grade):
    """Sum of the two columns equals the nDCG difference from the last policy."""
    n = min(len(grade), 10)
    d = 1. / np.log2(np.arange(n) + 2)
    gain = GAIN[grade]
    ideal = np.sort(gain)[::-1][:n] @ d
    order = np.argsort(-scores, axis=0, kind='stable')[:n]
    cumulative = gain[order].cumsum(0)
    gap = cumulative - cumulative[:, :, -1:]
    terms = gap * (d - np.r_[d[1:], 0.])[:, None, None] / (ideal or 1.)
    return np.stack([terms.clip(min=0.).sum(0), (-terms).clip(min=0.).sum(0)], axis=-1)


def row(ids, w, docs, grade, block, step, old):
    i, j = np.where(grade[:, None] > grade[None, :])
    z = docs[i].astype(float) - docs[j]
    r = radius(ids, w, z)
    effects = z @ step.T
    check((abs(effects) <= r[:, None] + 1.e-12).all(), 'Reach')
    score = docs @ (w + step).T
    mixed = score[:, None, :] + block[:, :, None]
    actual = metrics(mixed.reshape(len(grade), -1), grade).reshape(old.shape)
    check(np.allclose(actual, old, atol=1.e-12, rtol=0.), 'Original ranks')
    margin = mixed[i] - mixed[j]
    before = margin[:, :, -1]
    win = before > 0.
    change = eligible(before, r[:, None])
    repair = (~win[:, :, None]) & (margin > 0.)
    loss = win[:, :, None] & (margin <= 0.)
    check(not ((repair | loss) & ~change[:, :, None]).any(), 'Boundary')
    strata = np.stack([np.ones_like(win), change & win, change & ~win], axis=-1)
    count = strata.sum((0, 1))
    power = np.square(effects).T @ strata.sum(1)
    flips = np.stack([repair.sum(0), loss.sum(0)], axis=-1) / max(len(i), 1)
    parts = np.concatenate([flips, prefixes(mixed, grade)], axis=2)
    net = parts[..., ::2] - parts[..., 1::2]
    check(np.allclose(net, old - old[:, -1:], atol=1.e-12, rtol=0.), 'Attribution')
    return dict(count=count, power=power, parts=parts, tied=(margin == 0.).sum((0, 1)))


def replay(rows, offsets, steps, values):
    records, start = [], 0
    for q, (doc, grade) in enumerate(lists(rows)):
        stop = start + len(grade)
        records.append(row(rows['qi'][q], rows['qw'][q].astype(float), doc, grade,
                           offsets[start:stop], steps[q], values[q]))
        start = stop
    check(start == len(offsets), 'Products')
    return {k: np.stack([r[k] for r in records]) for k in records[0]}


def evaluate(saved):
    count = saved['count'].sum(0)
    power = saved['power'].sum(0)
    energy = np.divide(power, count, out=np.zeros_like(power), where=count > 0)
    change = saved['parts'].mean(1)
    table = np.column_stack([energy, change.mean(0)])
    learned = {k: dict(zip(FIELDS, t.tolist(), strict=True)) for k, t in zip(ARMS, table, strict=True)}
    delta = change[:, :2] - change[:, ARMS.index('greedy')][:, None]
    rng = np.random.default_rng(SEED)
    draws = [delta[rng.integers(len(delta), size=(64, len(delta)))].mean(1) for _ in range(64)]
    ci = np.quantile(np.concatenate(draws), [.025, .975], axis=0).transpose(1, 2, 0)
    transfer = (energy[:2, 1] < energy[ARMS.index('greedy'), 1]).all()
    return dict(learned=learned, info=count.tolist(), bounds=ci.tolist(),
                ties=saved['tied'].sum(0).tolist(), transfer=bool(transfer))
