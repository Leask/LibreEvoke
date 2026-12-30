"""Distill privileged per-query responses without online documents."""

import numpy as np
from scipy.stats import rankdata

from l1_encode import check
from l1211_separate import expected
from l1216_companions import score, transfer
from l1246_intervene import features, lists, metrics
from l1248_halfcross import ARMS as TEACHERS

SEED = 124901
PILOT = 32
MID = 256
FITS = ('signed', 'unsigned', 'plain', 'placebo', 'static')
ARMS = (*FITS, 'raw', 'reflect', 'idf', 'base', 'reverse')
FIELDS = ('pair', 'head', 'wins', 'net', 'private')


def unit(v):
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(norm == 0., 1., norm)


def targets(beta, values):
    plus, minus = [values[:, :, TEACHERS.index(k), 2:] for k in ('learn', 'reverse')]
    credit = (plus - minus).mean(2)
    real, fake = (unit(beta[:, :, :, j]) for j in range(2))
    credit = np.where((real != 0.).any(2) & (abs(credit) > 1.e-12), credit, 0.)
    signed = (credit[:, :, None] * real).mean(1)
    unsigned = (abs(credit[:, :, None]) * real).mean(1)
    placebo = (credit[:, :, None] * fake).mean(1)
    return dict(signed=signed, unsigned=unsigned, plain=real.mean(1),
                placebo=placebo, static=signed), credit


def describe(keys, w, model, bank):
    v, norm, intercept, gate, _ = model
    basic = features(keys, w, bank)[:, :, :4]
    check((gate[keys] > 0).all(), 'Inactive projection')
    more = []
    for ids, row in zip(keys, w, strict=True):
        m = v[ids] @ v[ids].T
        np.fill_diagonal(m, 0.)
        mean = m.sum(1) / 63.
        weighted = (m @ row) / (row.sum() - row)
        rms = np.sqrt((m ** 2).sum(1) / 63.)
        np.fill_diagonal(m, -np.inf)
        more.append(np.stack([norm[ids], intercept[ids], gate[ids], row / gate[ids],
                              mean, m.max(1), weighted, rms], axis=1))
    ranks = (rankdata(np.stack(more), axis=1) - 32.5) / 32.
    return np.concatenate([basic, ranks], axis=2)


def fit(x, y):
    check(x.shape[1:] == (64, 12) and np.isfinite(x).all(), 'Features')
    design = x.reshape(-1, 12)
    gram = np.eye(12) + design.T @ design / 64
    params = {}
    for k in FITS:
        size = 8 if k == 'static' else 12
        rhs = design.T @ y[k].ravel() / 64
        params[k] = np.zeros(12)
        params[k][:size] = np.linalg.solve(gram[:size, :size], rhs[:size])
    return params


def encode(ids, w, x, params):
    priorities = {k: np.einsum('qif,f->qi', x, b) for k, b in params.items()}
    priorities.update(raw=w, idf=x[:, :, 0] - x[:, :, 1])
    actions = {}
    for k, p in priorities.items():
        actions[k] = np.stack([transfer(*args)[0] for args in zip(ids, w, p, strict=True)])
    actions.update(base=np.zeros_like(w), reverse=-actions['signed'], reflect=-actions['raw'])
    for k, delta in actions.items():
        if k != 'base':
            check(np.array_equal(abs(delta).sum(1), abs(actions['raw']).sum(1)), 'Budget')
        after = w + delta
        check((after > 0.).all() and np.array_equal(after, after.astype('e')), 'FP16')
    return actions


def rank(data, x, params):
    ids, w = data['qi'], data['qw'].astype(float)
    actions = encode(ids, w, x, params)
    check(np.array_equal(actions['raw'], data['step']), 'Raw')
    steps = np.stack([actions[k] for k in ARMS], axis=1)
    values = np.stack([metrics(d @ (w[r] + steps[r]).T, g)
                       for r, (d, g) in enumerate(lists(data))])
    for j, k in enumerate(('accuracy', 'ndcg')):
        cols = [ARMS.index(name) for name in ('base', 'raw', 'reflect')]
        check(np.allclose(values[:, cols, j], data[k], rtol=0., atol=1.e-12), 'Reference')
    return values, steps


def means(values):
    result = {}
    for t, k in enumerate(ARMS):
        result[k] = {}
        for j, field in enumerate(FIELDS[:2]):
            v = values[:, t, j]
            check((v >= 0.).any(), 'No labels')
            result[k][field] = float(v[v >= 0.].mean())
    return result


def evaluate(rows, pairs, x, xp, params):
    values, steps = rank(rows, x, params)
    summary = means(values)
    actions = encode(pairs['qi'], pairs['qw'].astype(float), xp, params)
    old, saved = score(pairs, actions)
    for k in ARMS:
        summary[k].update({f: old[k][f] for f in FIELDS[2:]})
    margins = np.stack([saved['margin_' + k] for k in ('signed', 'reverse')], axis=1)
    w, p = expected(margins).sum(0)[:2]
    fair = {k: (summary['signed'][k] + summary['reverse'][k]) / 2 for k in FIELDS}
    fair.update(wins=float(w), net=float(p))
    summary['fair'] = fair
    gate = {f: all(summary['signed'][f] > summary[k][f] + 1.e-12 for k in (*ARMS[1:], 'fair'))
            for f in FIELDS[:4]}
    gate['private'] = summary['signed']['private'] >= max(summary[k]['private'] for k in ('base', 'raw'))
    return summary, gate, dict(**saved, steps=steps, values=values, x=x, xp=xp)
