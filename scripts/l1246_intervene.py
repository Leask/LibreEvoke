"""Regress measured ranking effects of paired feasible interventions."""

import numpy as np
from scipy.linalg import hadamard
from scipy.stats import rankdata

from l1_encode import check
from l1202_crosscodes import unpack
from l1211_separate import expected
from l1216_companions import score, transfer
from l1220_pairnoise import grid

SEED = 124601
DIM = 7
H = hadamard(64)[1:]
TRAINED = ('joint', 'pair', 'head', 'consensus', 'active', 'flip')
ARMS = (*TRAINED, 'base', 'raw', 'reflect', 'idf', 'reverse')
CONTROL = ('base', 'raw', 'reflect', 'idf', 'reverse', 'flip', 'fair')
FIELDS = ('pair', 'head', 'wins', 'net', 'private')
PILOT = 32
MID = 256


def moments(banks):
    width = banks[0].shape[1]
    df, total, squares = np.zeros((3, width))
    for x in banks:
        df += np.bincount(x.indices, minlength=width)
        total += np.bincount(x.indices, x.data, minlength=width)
        squares += np.bincount(x.indices, x.data.astype(float) ** 2, minlength=width)
    n = sum(x.shape[0] for x in banks)
    sd = np.sqrt(np.maximum(0., squares / n - (total / n) ** 2))
    return np.stack([df, sd, total / np.maximum(df, 1)], axis=1)


def features(ids, w, bank):
    check((ids >= 0).all() and ids.shape == w.shape and w.shape[1] == 64, 'Query')
    values = np.concatenate([w[:, :, None], bank[ids]], axis=2)
    ranks = (rankdata(values, axis=1) - 32.5) / 32.
    return np.concatenate([ranks, ranks[:, :, :1] * ranks[:, :, 1:]], axis=2)


def perturb(ids, w, index):
    rng = np.random.default_rng([SEED, index])
    # Random ties inside each orthogonal sign row, fixed for this query.
    priority = 64 * H[:, rng.permutation(64)] + rng.permuted(np.tile(np.arange(64), (63, 1)), axis=1)
    move = grid(np.tile(ids, (63, 1)), np.tile(w, (63, 1)), priority[:, :, None])
    delta = move(np.ones(1))
    check(np.array_equal(delta[0], transfer(ids, w, priority[0])[0]), 'Allocator')
    check(abs(delta).sum(1).min() > 0 and (abs(delta) <= .25 * w).all(), 'Budget')
    for after in (w + delta, w - delta):
        check(np.array_equal(after, after.astype('e')) and (after > 0).all(), 'Probe FP16')
    return delta


def accuracy(scores, grade):
    i, j = np.where(grade[:, None] > grade[None, :])
    return (scores[i] > scores[j]).mean(0) if len(i) else np.full(scores.shape[1], -1.)


def metrics(scores, grade):
    gain = np.array([0., .01, .1, 1.])[grade]
    disc = 1. / np.log2(np.arange(2, min(len(gain), 10) + 2))
    ideal = np.sort(gain)[::-1][:10] @ disc
    order = np.argsort(-scores, axis=0, kind='stable')[:10]
    head = disc @ gain[order] / ideal if ideal else np.full(scores.shape[1], -1.)
    return np.stack([accuracy(scores, grade), head], axis=1)


def lists(data):
    docs = unpack(data['di'], data['dw'])
    start = 0
    for ids, n in zip(data['qi'], data['length'], strict=True):
        end = start + int(n)
        yield docs[start:end, :][:, ids].toarray(), data['grade'][start:end]
        start = end
    check(start == docs.shape[0] == len(data['grade']), 'List coverage')


def responses(s, grade):
    def diff(x):
        a, b = np.split(x, 2)
        return a - b

    delta = diff(metrics(s, grade))
    a, b = (diff(accuracy(s[i::2], grade[i::2])) for i in (0, 1))
    consensus = np.where(a * b > 0., .5 * (a + b), 0.)
    return np.column_stack([delta.mean(1), delta, consensus])


def training(data, bank):
    ids, w = data['qi'], data['qw'].astype(float)
    f = features(ids, w, bank)
    gram, rhs, utility = [], [], []
    for r, (docs, grade) in enumerate(lists(data)):
        delta = perturb(ids[r], w[r], r)
        x = (delta @ f[r]) / (.5 * abs(delta[0]).sum())
        scores = docs @ np.vstack([w[r] + delta, w[r] - delta]).T
        y = responses(scores, grade)
        gram.append(x.T @ x / len(x))
        rhs.append(x.T @ y / len(x))
        utility.append(y)
    flip = np.random.default_rng(SEED + 1).choice([-1., 1.], len(ids))
    return dict(gram=np.stack(gram), rhs=np.stack(rhs), utility=np.stack(utility), flip=flip)


def fit(rows, n):
    g, b = rows['gram'][:n], rows['rhs'][:n]
    y = rows['utility'][:n]
    check(len(g) == n, 'Training size')
    active = (np.abs(y) > 1.e-12).any(1)
    gram = np.eye(DIM) + g.sum(0)
    beta = np.linalg.solve(gram, b.sum(0))
    params = dict(zip(TRAINED[:4], beta.T, strict=True))
    mask = active[:, 0]
    params['active'] = np.linalg.solve(np.eye(DIM) + g[mask].sum(0), b[mask, :, 0].sum(0))
    params['flip'] = np.linalg.solve(gram, rows['flip'][:n] @ b[:, :, 0])
    return params, active.sum(0).tolist()


def allocate(ids, w, bank, params):
    f = features(ids, w, bank)
    directions = {k: f @ b for k, b in params.items()}
    directions.update(raw=w, idf=f[:, :, 0] - f[:, :, 1])
    actions = {}
    for k, priority in directions.items():
        actions[k] = np.stack([transfer(*args)[0] for args in zip(ids, w, priority, strict=True)])
    actions.update(base=np.zeros_like(w), reverse=-actions['joint'], reflect=-actions['raw'])
    for k, change in actions.items():
        if k != 'base':
            check(np.array_equal(abs(change).sum(1), abs(actions['raw']).sum(1)), 'Equal cost')
        after = w + change
        check(np.array_equal(after, after.astype('e')) and (after > 0.).all(), 'Student FP16')
    return actions


def rank_lists(data, bank, params):
    ids, w = data['qi'], data['qw'].astype(float)
    actions = allocate(ids, w, bank, params)
    for i in (0, len(ids) - 1):
        one = allocate(ids[i:i + 1], w[i:i + 1], bank, params)
        check(all(np.array_equal(one[k][0], actions[k][i]) for k in ARMS), 'Isolated query')
    check(np.array_equal(data['step'], actions['raw']), 'Same budget')
    steps = np.stack([actions[k] for k in ARMS], axis=1)
    values = np.stack([metrics(docs @ (w[i] + steps[i]).T, grades)
                       for i, (docs, grades) in enumerate(lists(data))])
    for j, field in enumerate(('accuracy', 'ndcg')):
        cols = [ARMS.index(k) for k in ('base', 'raw', 'reflect')]
        check(np.allclose(values[:, cols, j], data[field], rtol=0., atol=1.e-12), 'List replay')
    return values, steps


def means(values):
    out = {}
    for i, k in enumerate(ARMS):
        out[k] = {}
        for j, field in enumerate(FIELDS[:2]):
            valid = values[:, i, j] >= 0
            check(valid.any(), 'Missing metric')
            out[k][field] = float(values[valid, i, j].mean())
    return out


def paired(values):
    diff = (values[:, 0] - values[:, ARMS.index('raw')]).mean(1)
    dist = np.random.default_rng(SEED + 2).choice(diff, (2000, len(diff))).mean(1)
    return dict(mean=float(diff.mean()), lower=float(np.quantile(dist, .05)),
                better=int((diff > 1.e-12).sum()), worse=int((diff < -1.e-12).sum()))


def evaluation(data, paired_data, bank, params):
    values, steps = rank_lists(data, bank, params)
    summary = means(values)
    actions = allocate(paired_data['qi'], paired_data['qw'].astype(float), bank, params)
    old, arrays = score(paired_data, actions)
    for k in ARMS:
        summary[k].update({f: old[k][f] for f in FIELDS[2:]})
    margin = np.stack([arrays['margin_' + k] for k in ('joint', 'reverse')], axis=1)
    w, p = expected(margin).sum(0)[:2]
    fair = {k: (summary['joint'][k] + summary['reverse'][k]) / 2 for k in FIELDS}
    fair.update(wins=float(w), net=float(p))
    summary['fair'] = fair
    target = summary['joint']
    check_gate = {f: all(target[f] > summary[k][f] + 1.e-12 for k in CONTROL) for f in FIELDS[:4]}
    check_gate['private'] = target['private'] >= max(summary[k]['private'] for k in ('base', 'raw'))
    info = dict(learned=summary, paired=paired(values), gate=check_gate)
    arrays.update(values=values, steps=steps)
    return info, arrays
