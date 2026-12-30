"""Predict action sensitivity across different products for one query."""

import numpy as np

from l1_encode import check
from l1246_intervene import lists
from l1305_marginflow import ARMS as OLD, PILOT, eligible, radius

ARMS = ('local', 'diagonal', 'global', 'length')
FIELDS = ('exposed', 'missed', 'loss', 'repair')
SEED = 130601
LEFT, RIGHT = [0, 1, 2], [3, 4, 5]


def relative(v):
    x, y = v[LEFT], v[RIGHT]
    return np.divide(x - y, x + y, out=np.zeros_like(x), where=x + y > 0.)


def forecast(donor, actions, bank):
    check(len(donor) >= 2, 'Insufficient donor products')
    v = np.var(donor.astype(float), axis=0, ddof=1)
    square = actions ** 2
    estimates = np.column_stack([np.var(donor @ actions.T, axis=0, ddof=1),
                                 square @ v, square @ bank, square.sum(1)])
    return relative(estimates)


def target(ids, w, docs, grade, block, step):
    i, j = np.where(grade[:, None] > grade[None, :])
    z = docs[i].astype(float) - docs[j]
    limit = radius(ids, w, z)
    score = (docs @ (w + step).T)[:, None, :] + block[:, :, None]
    margin = score[i] - score[j]
    m = margin[..., -1]
    exposed = eligible(m, limit[:, None])
    valid = np.stack([exposed & (m > 0.), exposed & (m <= 0.)], axis=-1)
    count = valid.sum((0, 1))
    energy = ((z @ step[:-1].T) ** 2).T @ valid.sum(1)
    flip = (margin[..., :-1] > 0.) != (m > 0.)[:, :, None]
    rates = flip.reshape(-1, 6).astype(float).T @ valid.reshape(-1, 2)
    rates /= count.clip(min=1)
    return np.column_stack([relative(energy), rates[LEFT] - rates[RIGHT]]), count


def replay(rows, offsets, steps, moments):
    check(OLD == ('a', 'b', 'spread', 'fake_a', 'fake_b', 'greedy', 'base'), 'Policy order')
    check(not steps[:, -1].any(), 'Reference')
    x = np.zeros((len(steps), 2, 3, 4))
    y = np.zeros_like(x)
    n = np.zeros((len(steps), 2, 2), dtype=int)
    bank, start = moments.mean(0), 0
    for h, (doc, grade) in enumerate(lists(rows)):
        ids, w = rows['qi'][h], rows['qw'][h].astype(float)
        block = offsets[start:start + len(doc)]
        start += len(doc)
        for side in (0, 1):
            donor, dst = doc[side::2], slice(1 - side, None, 2)
            if len(donor) < 2:
                continue
            x[h, side] = forecast(donor, steps[h, :-1], bank[ids])
            y[h, side], n[h, side] = target(ids, w, doc[dst], grade[dst], block[dst], steps[h])
    check(start == len(offsets), 'Products')
    return dict(x=x, y=y, count=n)


def moments(x, y, valid):
    """Produce query contributions to six sets of group-specific moments."""
    weight = valid / valid.sum(1, keepdims=True).clip(min=1)
    a, b = x, y[..., None]
    batch = np.concatenate([np.ones_like(b), a, b, a * a, b * b, a * b], axis=-1)
    return (batch * weight[:, :, None, None]).reshape(len(x), -1)


def correlation(stats):
    v = stats.reshape(len(stats), 6, 15)
    n, x, y, xx, yy, xy = np.split(v, [1, 5, 6, 10, 11], axis=2)
    n = np.where(n > 0., n, 1.)
    cov = (xy - x * y / n).sum(1)
    vx = (xx - x * x / n).sum(1)
    vy = (yy - y * y / n).sum(1)
    scale = np.sqrt(np.maximum(0., vx) * np.maximum(0., vy))
    return np.divide(cov, scale, out=np.zeros_like(cov), where=scale > 1.e-12)


def evaluate(saved):
    x, y, n = saved['x'], saved['y'], saved['count']
    parts = [moments(x, y[..., j], n[..., j % 2] > 0) for j in range(4)]
    rng = np.random.default_rng(SEED)
    stats = np.column_stack(parts)
    result = [stats.sum(0, keepdims=True)]
    for _ in range(32):
        weights = rng.multinomial(len(x), np.full(len(x), 1. / len(x)), size=128)
        result.append(weights @ stats)
    values = np.stack([correlation(t) for t in np.split(np.vstack(result), 4, axis=1)], axis=2)
    learned = {k: dict(zip(FIELDS, v.tolist(), strict=True)) for k, v in zip(ARMS, values[0], strict=True)}
    delta = values[1:, :1] - values[1:, 1:]
    bounds = np.quantile(delta, [.025, .975], axis=0).transpose(1, 2, 0)
    win, _, loss, repair = values[0, 0]
    transfer = win > 0. and (bounds[:, 0, 0] > 0.).all()
    return dict(learned=learned, counts=n.sum((0, 1)).tolist(), active=(n.sum(1) > 0).sum(0).tolist(),
                bounds=bounds.tolist(), transfer=bool(transfer), passed=bool(transfer and loss > max(0., repair)))
