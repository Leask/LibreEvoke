"""Nested, root-held TRAIN check of query-only mass allocation."""

from hashlib import sha256
import json
from typing import NamedTuple

import numpy as np

from l3_train_audit import PINS, accuracy, folder, require


STEPS = np.array([0., 1 / 64, 1 / 8, 1 / 4])
SEEDS = (31011, 31013, 31019)


def unit(x, axes=-1):
    n = np.sqrt((x * x).sum(axis=axes, keepdims=True))
    return x / np.where(n > 0, n, 1.)


def direction(p, scores):
    """Intersect cumulative mass intervals with disjoint donor and sink tails."""
    require(np.all(p > 0) and np.max(p) < .25)
    require(np.allclose(p.sum(1), 1.) and np.all(np.ptp(scores, axis=1) > 0))
    order = np.argsort(scores, axis=1, kind='stable')
    size = np.take_along_axis(p, order, axis=1)
    end = size.cumsum(axis=1)
    donor = np.clip(.5 - (end - size), 0, size) * 2
    sink = np.clip(end - .75, 0, size) * 4
    move = np.zeros_like(p)
    np.put_along_axis(move, order, sink - donor, axis=1)
    require(np.allclose(move.sum(1), 0.) and np.allclose(abs(move).sum(1), 2.))
    require(np.all(p + STEPS[-1] * move > 0))
    return move


def features(w, h, e, scores):
    mass = w.sum(1, keepdims=True)
    p = w / mass

    def norm(x):
        return np.linalg.norm(np.einsum('nk,nkd->nd', p, x), axis=1)

    mean = (p * scores).sum(1)
    sd = np.sqrt((p * (scores - mean[:, None]) ** 2).sum(1))
    return np.column_stack((
        np.log(mass), -(p * np.log(p)).sum(1), p.max(1), norm(h), norm(e),
        mean, sd, np.ptp(scores, axis=1),
    ))


class Slate(NamedTuple):
    w: np.ndarray
    h: np.ndarray
    e: np.ndarray
    sem: np.ndarray
    lex: np.ndarray
    diff: np.ndarray
    gap: np.ndarray
    linear: np.ndarray


def prepare(w, h, e, docs, lex, signs):
    require(np.all(abs(signs) == 1))
    n = len(w)
    high = np.where(signs > 0, 0, 1) + np.array([0, 2])
    pos = np.column_stack((high.repeat(2, axis=1), np.tile(np.arange(4), (n, 1))))
    neg = np.column_stack((np.tile(high ^ 1, (1, 2)), np.full((n, 4), 4)))
    row = np.arange(n)[:, None]
    sem = np.einsum('ndk,nk->nd', docs, w)
    diff = docs[row, pos] - docs[row, neg]
    gap = np.stack([x[row, pos] - x[row, neg] for x in (sem, lex)], axis=2)
    mean = gap[:, :, :1] / w.sum(1)[:, None, None]
    linear = unit(w[:, None] * (diff - mean))
    return Slate(w, h, e, sem, lex, diff, gap, linear)


def fit_direction(data, ids):
    scale = [x[ids].var(axis=1).mean() for x in (data.sem, data.lex)]
    require(min(scale) > 0)
    alpha = np.sqrt(scale[0] / scale[1])
    violated = (data.gap[ids] @ [1., alpha]) <= 0
    coeff = (data.linear[ids] * violated[:, :, None]).sum(1)
    left = data.e[ids].transpose(0, 2, 1) * coeff[:, None, :]
    votes = unit(left @ data.h[ids], (1, 2))
    return unit(votes.sum(0), (0, 1)), alpha


def controls(x, y, target):
    varying = np.ptp(x, axis=0) > 0
    x, target = x[:, varying], target[:, varying]
    mean, sd = x.mean(0), x.std(0)
    require(np.all(sd > 0))
    z = (x - mean) / sd
    beta = np.linalg.solve(z.T @ z + len(z) * np.eye(z.shape[1]), z.T @ (y - y.mean(0)))
    gain = ((target - mean) / sd) @ beta + y.mean(0)
    require(np.isfinite(gain).all())
    return np.column_stack((np.zeros(len(target)), gain)).argmax(1)


def apply_query(data, ids, matrix):
    w, h, e = data.w[ids], data.h[ids], data.e[ids]
    scores = ((h @ matrix.T) * e).sum(2)
    return features(w, h, e, scores), scores


def evaluate(data, ids, scores, alpha, steps=STEPS):
    w = data.w[ids]
    mass = w.sum(1, keepdims=True)
    delta = direction(w / mass, scores) * mass
    effect = np.einsum('nck,nk->nc', data.diff[ids], delta)
    before = data.gap[ids] @ [1., alpha]
    return accuracy(before[:, None, :] + steps[None, :, None] * effect[:, None, :])


def held_policy(data, folds, outer):
    """Neither the direction nor its step rule sees any held question's slate."""
    inner = [fold for i, fold in enumerate(folds) if i != outer]
    inputs, outputs = [], []
    for i, valid in enumerate(inner):
        train = np.concatenate([part for j, part in enumerate(inner) if j != i])
        matrix, alpha = fit_direction(data, train)
        x, scores = apply_query(data, valid, matrix)
        y = evaluate(data, valid, scores, alpha)
        inputs.append(x)
        outputs.append((y[:, 1:] - y[:, :1]).mean(2))
    matrix, alpha = fit_direction(data, np.concatenate(inner))
    target, scores = apply_query(data, folds[outer], matrix)
    return controls(np.vstack(inputs), np.vstack(outputs), target), scores, alpha


def shuffled(values, choices):
    # All permutations have the same per-row marginal, including fixed points.
    probs = np.bincount(choices, minlength=len(STEPS)) / len(choices)
    return np.einsum('nac,a->nc', values, probs)


def gain_rows(delta):
    return np.stack([np.maximum(delta, 0), np.maximum(-delta, 0)], axis=-1)


def prefix(raw, n, pin):
    """Decode only the requested rows of the canonical compact array."""
    require(raw.startswith('[') and n > 0)
    end, rows = 0, []
    decoder = json.JSONDecoder()
    for i in range(n):
        require(raw[end] == (',' if i else '['))
        value, end = decoder.raw_decode(raw, end + 1)
        rows.append(value)
    require(raw[end] in ',]' and sha256((raw[:end] + ']').encode()).hexdigest() == pin)
    return rows


def read_data(base):
    train, selection = folder(base, 'ta3103')
    feat, _ = folder(base, 'tb3101')
    blocks = []
    for name in ('block-0-32.npz', 'block-32-256.npz'):
        with np.load(feat / name, allow_pickle=False) as fd:
            blocks.append(dict(fd))
    x = {k: np.concatenate([block[k] for block in blocks]) for k in blocks[0]}
    docs = np.zeros((256, 5, 64))
    for i in range(256):
        for j in range(5):
            _, a, b = np.intersect1d(x['qk'][i], x['dk'][i, j], return_indices=True)
            docs[i, j, a] = x['dw'][i, j, b]
    pins = selection['prefixes']['256']
    signs = np.asarray(prefix((train / 'both.json').read_text(), 256, pins['labels']['both']))
    require(signs.shape == (256, 2))
    verify = prefix((train / 'inputs.json').read_text(), 256, pins['inputs'])
    require(np.array_equal(x['lex'], [row[1] for row in verify]))
    h, e = x['vectors'].astype(float).transpose(1, 0, 2, 3)
    return prepare(x['qw'].astype(float), h, e, docs, x['lex'], signs)


def partition(data, seed):
    n = len(data.w)
    folds = np.split(np.random.default_rng(seed).permutation(n), 4)
    choices = np.zeros(n, dtype=int)
    baseline = np.zeros((n, 8))
    decisions = sha256()
    changes = {}
    states = np.zeros((n, 4), dtype=int)
    scales = []
    for outer, ids in enumerate(folds):
        pick, scores, alpha = held_policy(data, folds, outer)
        scales.append(float(alpha))
        choices[ids] = pick
        for part in (ids, pick, scores):
            decisions.update(part.tobytes())
        mean_step = np.array([STEPS[pick].mean()])
        forward = evaluate(data, ids, scores, alpha)
        reverse = evaluate(data, ids, -scores, alpha)
        baseline[ids] = before = forward[:, 0]
        delta = forward - before[:, None]
        net = delta.sum(2)
        states[ids] = np.column_stack((
            np.any(net > 0, axis=1), np.any(net < 0, axis=1),
            np.any(delta != 0, axis=(1, 2)),
            np.any(reverse.sum(2) > before.sum(1)[:, None], axis=1),
        ))
        row = np.arange(len(ids))
        plans = {
            'noop': delta[:, 0], 'tiny': delta[:, 1],
            'medium': delta[:, 2], 'large': delta[:, 3],
            'policy': delta[row, pick],
            'matched': evaluate(data, ids, scores, alpha, mean_step)[:, 0] - before,
            'oracle': delta[row, net.argmax(1)],
            'reverse_oracle': reverse[row, reverse.sum(2).argmax(1)] - before,
        }
        for label, values in plans.items():
            if label not in changes:
                changes[label] = np.empty((n, 8, 2))
            changes[label][ids] = gain_rows(values)
        if 'shuffle' not in changes:
            changes['shuffle'] = np.empty((n, 8, 2))
        for side in range(2):
            changes['shuffle'][ids, :, side] = shuffled(gain_rows(delta)[..., side], pick)
    up, down, changed, rev = states.astype(bool).T
    meta = dict(
        seed=seed, decision_sha256=decisions.hexdigest(),
        scales=scales, count=np.bincount(choices, minlength=4).tolist(),
        spent=float(STEPS[choices].mean()),
        frozen=baseline.reshape(n, 2, 4).mean((0, 2)).tolist(),
        flat=int((~changed).sum()), offset=int((changed & ~up & ~down).sum()),
        upside=int(up.sum()), downside_only=int((down & ~up).sum()),
        reverse_upside=int(rev.sum()), reverse_only=int((rev & ~up).sum()),
        moved_upside=int(((choices > 0) & up).sum()),
        moved_downside=int(((choices > 0) & down & ~up).sum()),
    )
    return changes, meta


def aggregate(parts):
    n = len(parts[0][0]['policy'])
    effects, table = {}, {}
    for arm in parts[0][0]:
        by_seed = np.stack([changes[arm] for changes, _ in parts])
        gains, harms = by_seed.mean(0).reshape(n, 2, 4, 2).sum((0, 2)).T
        effects[arm] = (by_seed[..., 0] - by_seed[..., 1]).mean(2)
        table[arm] = dict(gained=gains.tolist(), harmed=harms.tolist(),
                          net=(gains - harms).tolist())
    rows = np.random.default_rng(32019).integers(n, size=(4096, n))
    contrasts = {}
    for arm in ('noop', 'matched', 'shuffle', 'tiny', 'medium', 'large'):
        paired = effects['policy'] - effects[arm]
        samples = paired.mean(0)[rows].mean(1)
        contrasts[arm] = dict(
            by_seed=paired.mean(1).tolist(), mean=float(paired.mean()),
            interval=np.quantile(samples, [.025, .975]).tolist(),
        )
    passes = table['policy']['net'][1] >= 0 and all(
        min(contrasts[name]['by_seed']) > 0 and contrasts[name]['interval'][0] > 0
        for name in ('noop', 'matched', 'shuffle')
    )
    return dict(arms=table, contrasts=contrasts, partitions=[x[1] for x in parts],
                continue_controller=passes)


def study(base):
    data = read_data(base)
    return dict(inputs={k: PINS[k] for k in ('ta3103', 'tb3101')},
                numpy=np.__version__, max_share=float((data.w / data.w.sum(1)[:, None]).max()),
                **aggregate([partition(data, seed) for seed in SEEDS]))
