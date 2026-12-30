"""Split a shared source ridge solution by native orientation agreement."""

import numpy as np

from l1_encode import check
from l1211_separate import evidence
from l1216_companions import score, transfer
from l1226_queryfield import representation
from l1229_contrastmap import GRID, assign_one, train
from l1232_labeldelta import signs

DRAWS = 31
NULL = tuple('control_%02d' % i for i in range(DRAWS))
ARMS = ('base', 'raw', 'pooled', 'support', 'correction', 'balanced', *NULL)


def fit(source):
    (x, y, params), _ = train(source)
    w, _, _, gap = evidence(source)
    pair = (w * gap).sum(1).reshape(-1, 2)
    flags, bins = signs(pair, source['target'])
    agree = flags[1]
    shuffled = flags[2:2 + DRAWS] * agree
    groups = np.vstack([agree, shuffled]) > 0
    for b in np.unique(bins):
        counts = groups[:, bins == b].sum(1)
        check((counts == counts[0]).all(), 'Stratum counts')
    return x, y.tocsc(), params, groups.astype(float)


def balance(a, b):
    def unit(z):
        v = z - z.mean(1, keepdims=True)
        norm = np.linalg.norm(v, axis=1, keepdims=True)
        return v / np.where(norm > 0., norm, 1.)

    out = unit(a) + unit(b)
    flat = np.all(out == 0., axis=1)
    out[flat] = (a + b)[flat]
    return out


def encode(model, ids, w):
    x, y, params, groups = model
    q = representation(ids, w, 'full')
    kernel = (q @ x.T).toarray() - x @ params['shift']
    coef = np.einsum('ij,jk->ik', kernel, params['inv'])
    heads, steps = [], {k: [] for k in ARMS}
    for slots, wt, c in zip(ids, w, coef, strict=True):
        raw = transfer(slots, wt, wt)[0]
        signals = y[:, slots].toarray() * c[:, None]
        pooled = signals.sum(0)
        support = groups @ signals
        correction = pooled - support
        both = balance(support, correction)
        values = np.vstack([pooled, support[0], correction[0], both])
        heads.append(values[:3])
        steps['base'].append(np.zeros_like(wt))
        steps['raw'].append(raw)
        for key, v in zip(ARMS[2:], values, strict=True):
            priority = np.rint(v * GRID) / GRID
            steps[key].append(assign_one(raw, priority, wt, False))
    return {k: np.stack(v) for k, v in steps.items()}, np.stack(heads)


def judgments(scores):
    def losses(k):
        return scores[k]['wins'] - scores[k]['net']

    primary = scores['balanced']
    q95 = {k: sorted(scores[t][k] for t in NULL)[29] for k in ('wins', 'net')}
    ranking = all(primary[k] > max(q95[k], *(scores[t][k] for t in ARMS[:5])) for k in q95)
    fewer = losses('balanced') < losses('pooled') and losses('balanced') <= losses('base')
    retained = all(primary['private'] >= scores[k]['private'] for k in ('base', 'pooled'))
    return dict(q95=q95, ranking=ranking, fewer=fewer, retained=retained,
                passed=ranking and fewer and retained)


def evaluate(source, target, reference):
    model = fit(source)
    ids, w = target['qi'], target['qw'].astype(float)
    steps, heads = encode(model, ids, w)
    check(np.array_equal(np.rint(heads[:, 0] * GRID) / GRID, reference[:len(w)]), 'Pooled drift')
    for i in (0, len(ids) - 1):
        individual, _ = encode(model, ids[i:i + 1], w[i:i + 1])
        for key in steps:
            check(np.array_equal(individual[key][0], steps[key][i]), 'Single query drift')
    raw = steps['raw']
    for key, move in steps.items():
        if key == 'base':
            continue
        same = (np.sort(move) == np.sort(raw)).all(1)
        reverse = (np.sort(move) == np.sort(-raw)).all(1)
        check((same | reverse).all(), 'Movement')
        check(np.array_equal(w + move, (w + move).astype('e')) and (w + move > 0.).all(), 'Storage')
    scores, arrays = score(target, steps)
    saved = {k: v.reshape(len(w) // 2, 2, -1) for k, v in arrays.items()}
    saved['heads'] = heads.reshape(-1, 2, 3, 64)
    saved['groups'] = model[3].astype(bool)
    return dict(learned=scores, gate=judgments(scores)), saved
