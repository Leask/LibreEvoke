"""A source-only teacher based on rank discounts under random competitors."""

import numpy as np

from l1_encode import check
from l1246_intervene import lists, metrics
from l1250_influence import choose
from l1299_topcross import FIELDS, GAIN, PILOT

ARMS = ('pool', 'full', 'gain', 'rank', 'unit', 'reverse', 'raw', 'base')
SEED = 130001


def discounts(n):
    """Indexed by zero-based position in the unthinned order."""
    d = 1. / np.log2(np.arange(n) + 2)
    d[10:] = 0.
    first = d.cumsum() / np.arange(1, n + 1)
    # The other member of the pair is always ahead of the second.
    second = np.zeros_like(d)
    second[1:] = d[1:].cumsum() / np.arange(1, n)
    return d, first, second


def weights(grade, scores, i, j):
    ranks = np.argsort(np.argsort(-scores, axis=0, kind='stable'), axis=0)
    lo, hi = np.minimum(ranks[i], ranks[j]), np.maximum(ranks[i], ranks[j])
    d, first, second = discounts(len(grade))
    pooled = (first[lo] - second[hi]).mean(1)
    full = (d[lo] - d[hi]).mean(1)
    gap = GAIN[grade[i]] - GAIN[grade[j]]
    check((pooled > 0.).all() and (gap > 0.).all(), 'Strict pairs')
    return np.stack([gap * pooled, gap * full, gap, pooled, np.ones(len(i))])


def actions(ids, w, raw, docs, grade, offsets):
    i, j = np.where(grade[:, None] > grade[None, :])
    v = weights(grade, (docs @ w)[:, None] + offsets, i, j)
    z = docs[i].astype(float) - docs[j]
    z -= z.mean(1, keepdims=True)
    norm = np.linalg.norm(z, axis=1)
    scale = 1. / np.where(norm > 0., norm, 1.)
    priority = (v * scale) @ z / max(len(z), 1)
    steps = [choose(ids, w, raw, g) for g in priority]
    delta = np.stack([*steps, -steps[0], raw, np.zeros_like(w)])
    check((abs(delta[:-1]).sum(1) == abs(raw).sum()).all(), 'Movement')
    check(not delta.sum(1).any() and (abs(delta) <= .25 * w).all(), 'Caps')
    check(np.array_equal(w + delta, (w + delta).astype('e')), 'Precision')
    return delta, len(i), int((v[1] == 0.).sum())


def replay(rows, offsets, reference):
    n, start = len(rows['qi']), 0
    steps = np.empty((n, 2, len(ARMS), 64))
    value = np.empty((n, 2, 4, len(ARMS), 2))
    counts = np.empty((n, 2, 2), dtype='i4')
    for h, (docs, grade) in enumerate(lists(rows)):
        block = offsets[start:start + len(grade)]
        start += len(grade)
        w = rows['qw'][h].astype(float)
        for side in (0, 1):
            src, dst = slice(side, None, 2), slice(1 - side, None, 2)
            delta, pairs, tail = actions(rows['qi'][h], w, rows['step'][h],
                                         docs[src], grade[src], block[src])
            steps[h, side] = delta
            counts[h, side] = pairs, tail
            hybrid = docs[dst] @ (w + delta).T
            for c in range(4):
                value[h, side, c] = metrics(hybrid + block[dst, c, None], grade[dst])
    check(start == len(offsets), 'Product count')
    check(np.array_equal(steps[:, :, ARMS.index('unit')], reference), 'Equal votes')
    return dict(steps=steps, value=value, counts=counts)


def evaluate(saved):
    v = saved['value']
    diff = (v - v[..., -1:, :]).mean((1, 2))
    learned = {arm: dict(zip(FIELDS, x.tolist(), strict=True))
               for arm, x in zip(ARMS, diff.mean(0), strict=True)}
    contrast = diff[:, :1, 1] - diff[:, [4, 1], 1]
    rng = np.random.default_rng(SEED)
    blocks = [contrast[rng.integers(len(v), size=(128, len(v)))].mean(1)
              for _ in range(32)]
    bounds = np.quantile(np.concatenate(blocks), [.025, .975], axis=0).T
    steps = saved['steps']
    changed = (steps[:, :, :1] != steps).any(-1).sum((0, 1))
    return dict(learned=learned, bounds=bounds.tolist(), changed=changed.tolist(),
                info=saved['counts'].sum((0, 1)).tolist())


def promote(record):
    learned = record['learned']
    pool = learned['pool']
    return (all(lo > 0 for lo, _ in record['bounds']) and record['changed'][4] > 0
            and all(pool['ndcg'] > learned[k]['ndcg'] for k in ARMS[1:])
            and all(pool['accuracy'] >= learned[k]['accuracy'] for k in ('unit', 'base')))
