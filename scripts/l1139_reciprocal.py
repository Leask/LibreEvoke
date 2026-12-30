"""Query-clustered comparisons on two existing supervised banks."""

from hashlib import sha256

import numpy as np

from l1_encode import check
from l13_data import GAINS
from l1134_supervision import ORDER

ARMS = ('soft', 'source', 'even', 'reverse', 'null',
        'guard_source', 'guard_even', 'guard_reverse')
CONTROLS = ('soft', 'source', 'guard_even', 'guard_reverse')
GAINS8 = np.array([GAINS[k] for k in ORDER])
PANELS = ('matched', 'selected', 'unused', 'single')


def stamp(x):
    return sha256(np.ascontiguousarray(x, dtype='<i8').tobytes()).hexdigest()


def panels(y, pairs):
    check(y.ndim == 2 and y.shape[1] == 8, 'Grades')
    check(len(pairs) and np.unique(pairs).size == pairs.size, 'Repeating product')
    check(pairs.min() >= 0 and pairs.max() < y.size, 'Pair range')
    i, j = pairs.T
    check(np.all(i // 8 == j // 8) and np.all(y.flat[i] > y.flat[j]), 'Mismatch')
    count = np.bincount(i // 8, minlength=len(y))
    check(np.isin(count, [0, 2]).all(), 'Dose')
    largest = (y[:, :, None] == np.arange(4)).sum(axis=1).max(axis=1)
    masks = {'selected': count == 2, 'unused': (count == 0) & (largest <= 6),
             'single': largest == 7}
    q, a, b = np.where(y[:, :, None] > y[:, None, :])
    all_pairs = np.column_stack([q * 8 + a, q * 8 + b])
    check(np.all(sum(masks.values()) == (largest < 8)), 'Partition')
    out = {'matched': pairs}
    for key, keep in masks.items():
        out[key] = all_pairs[keep[q]]
    return out


def ndcg(y, scores):
    order = np.argsort(-scores, axis=2, kind='stable')[:, :, :3]
    gain = GAINS8[y]
    dcg = np.take_along_axis(gain[None], order, axis=2)
    w = 1. / np.log2(np.arange(2, 5))
    best = np.sort(gain, axis=1)[:, ::-1][:, :3] @ w
    check((best > 0.).all(), 'Missing gain')
    return (dcg @ w) / best[None]


def measure(y, edges, scores, slates=True):
    i, j = edges.T
    ids, query, count = np.unique(i // 8, return_inverse=True, return_counts=True)
    check(len(ids) and scores.shape[1:] == (len(ARMS), y.size), 'Score layout')
    check(np.isfinite(scores).all(), 'Missing scores')
    grades = y.ravel().astype(int)
    arms = {}
    for col, key in enumerate(ARMS):
        block = scores[:, col]
        m = block[:, i] - block[:, j]
        # Compare integers before division; an exact tie must stay a tie.
        wins = np.bincount(query, (m > 0.).sum(0)).astype(int)
        if col == 0:
            base = wins
        tally = [int(np.sum(wins < base)), int(np.sum(wins == base)), int(np.sum(wins > base))]
        mean = np.bincount(query, m.mean(0)) / count
        a = dict(accuracy=float(np.mean(wins / count) / len(block)),
                 margin=float(mean.mean()), change=tally)
        if slates:
            row = block.reshape(len(block), -1, 8)[:, ids]
            a['ndcg'] = float(ndcg(y[ids], row).mean())
        arms[key] = a
    return dict(n=len(ids), pairs=len(edges), exact=int(np.sum(grades[i] == 3)),
                adjacent=int(np.sum(grades[i] - grades[j] == 1)), arms=arms)


def inspect(y, pairs, scores):
    out = {k: measure(y, edges, scores, k != 'matched')
           for k, edges in panels(y, pairs).items()}
    gates = {}
    for key in PANELS[:3]:
        arms = out[key]['arms']
        target = arms['guard_source']
        gates[key] = all(target['accuracy'] > arms[k]['accuracy'] + 1.e-12 for k in CONTROLS)
        if key != 'matched':
            gates[key + '_ndcg'] = target['ndcg'] + 1.e-12 >= arms['soft']['ndcg']
    return dict(panels=out, gates=gates, passed=all(gates.values()))
