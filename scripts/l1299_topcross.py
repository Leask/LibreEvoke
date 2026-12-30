"""Reconcile actual swaps with held-product utility on historical TRAIN."""

import numpy as np

from l1_encode import check
from l1220_pairnoise import grid
from l1246_intervene import lists, metrics

ARMS = ('pair', 'head', 'plus', 'minus', 'unchanged', 'residual')
FIELDS = ('accuracy', 'ndcg')
PILOT = 32
SEED = 129901
EPS = 1.e-12
GAIN = np.array([0., .01, .1, 1.])


def crossings(scores, grade):
    """Canonical insertion path from column 1 to column 0."""
    gain = GAIN[grade]
    disc = 1. / np.log2(np.arange(len(grade)) + 2)
    disc[10:] = 0.
    ideal = np.sort(gain)[::-1] @ disc
    plus, minus = np.argsort(-scores[:, :2], axis=0, kind='stable').T
    order = minus.tolist()
    count, effect = np.zeros(4, dtype='i4'), np.zeros(4)
    for target, item in enumerate(plus):
        index = order.index(item, target)
        for j in range(index, target, -1):
            difference = gain[item] - gain[order[j - 1]]
            if difference:
                k = 0 if j == 1 else 1 if j < 10 else 2 if j == 10 else 3
                count[k] += 1
                effect[k] += difference * (disc[j - 1] - disc[j]) / ideal
        order.insert(target, order.pop(index))
    check(np.array_equal(order, plus), 'Insertion')
    return count, effect


def replay(rows, offsets):
    w = rows['qw'].astype(float)
    move = grid(rows['qi'], w, w[:, :, None])(np.ones(1))
    check(np.array_equal(rows['step'], move), 'Prior step')
    weights = np.stack([w + move, w - move, w], axis=2)
    check(np.array_equal(weights, weights.astype('e')), 'Quantization')
    shape = (len(w), 2, 4)
    value = np.zeros((*shape, 3, 2))
    count = np.zeros((*shape, 4), dtype='i4')
    ties = np.zeros(shape, dtype='i4')
    effect = np.zeros(count.shape)
    start = 0
    for h, (docs, grade) in enumerate(lists(rows)):
        score = docs @ weights[h]
        block = offsets[start:start + len(grade)]
        start += len(grade)
        for side in range(2):
            y = grade[side::2]
            i, j = np.where(y[:, None] > y[None, :])
            for c in range(4):
                s = score[side::2] + block[side::2, c, None]
                at = (h, side, c)
                value[at] = metrics(s, y)
                count[at], effect[at] = crossings(s, y)
                ties[at] = (s[i, :2] == s[j, :2]).sum()
    check(start == len(offsets), 'Lexical coverage')
    check(np.allclose(effect.sum(-1), value[..., 0, 1] - value[..., 1, 1],
                      atol=EPS, rtol=0.), 'Swap accounting')
    return dict(value=value, count=count, effect=effect, ties=ties, length=rows['length'])


def vote(diff):
    return np.where(abs(diff) > EPS, np.sign(diff), 0.)


def residual(head, pair, length):
    out = np.zeros_like(head, dtype=float)
    for side in range(2):
        size = (length.astype(int) + 1 - side) // 2
        group = pair[:, side] + 3 * (size > 10)
        for key in np.unique(group):
            ix = group == key
            signs = head[ix, side]
            out[ix, side] = signs - signs.mean()
    return out


def project(value, length):
    plus, minus, base = value.mean(2).transpose(2, 0, 1, 3)
    delta = (plus - minus) / 2.
    pair, head = vote(2. * delta).transpose(2, 0, 1)
    fixed = np.ones_like(pair)
    signs = (pair, head, fixed, -fixed, residual(head, pair, length))
    targets = delta[:, ::-1]
    impact = {k: (sign[:, :, None] * targets).mean(1)
              for k, sign in zip((*ARMS[:4], 'residual'), signs, strict=True)}
    impact['unchanged'] = (base - (plus + minus) / 2.).mean(1)
    cap = (abs(pair - head) * abs(targets[..., 1])).mean(1)
    check((abs(impact['pair'][:, 1] - impact['head'][:, 1]) <= cap + EPS).all(), 'Upper bound')
    return impact, dict(
        both=int(np.all(head != 0., axis=1).sum()),
        different=int((head != pair).sum()),
        opposite=int((head * pair < 0.).sum()),
        overlap=int(((head != pair) & (head[:, ::-1] != 0.)).sum()),
        cap=float(cap.mean()),
    )


def intervals(x):
    rng = np.random.default_rng(SEED)
    blocks = [x[rng.integers(len(x), size=(128, len(x)))].mean(1) for _ in range(32)]
    return np.quantile(np.concatenate(blocks), [.025, .975], axis=0).T.tolist()


def evaluate(saved):
    impact, info = project(saved['value'], saved['length'])
    learned = {k: dict(zip(FIELDS, v.mean(0).tolist())) for k, v in impact.items()}
    head = impact['head'][:, 1]
    bounds = intervals(np.stack([head - impact['pair'][:, 1], head], axis=1))
    return dict(learned=learned, info=info, bounds=bounds,
                swaps=saved['count'].sum((0, 1, 2)).tolist(),
                mass=abs(saved['effect']).sum((0, 1, 2)).tolist(),
                ties=int(saved['ties'].sum()))


def promote(record):
    values = record['learned']
    return (all(lo > 0 for lo, _ in record['bounds'])
            and values['residual']['ndcg'] > 0.
            and all(values['head']['ndcg'] > values[k]['ndcg'] for k in ('plus', 'minus'))
            and all(values['head'][k] >= values['unchanged'][k] for k in FIELDS))
