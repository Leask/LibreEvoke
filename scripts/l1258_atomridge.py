"""Learn per-atom preference slopes from independent source queries."""

import numpy as np
from scipy import sparse

from l1_encode import check
from l1202_crosscodes import WIDTH
from l1211_separate import expected
from l1216_companions import score, transfer
from l1246_intervene import lists, metrics
from l1249_credit import FIELDS, MID, PILOT
from l1251_farvote import screen

FITS = ('context', 'prior', 'total', 'native_far', 'roll')
ARMS = (*FITS, 'raw', 'reflect', 'base', 'reverse')


def incidence(ids):
    check(ids.shape[1] == 64 and (ids >= 0).all() and (ids < WIDTH).all(), 'Q64')
    loc = np.repeat(np.arange(len(ids)), 64)
    x = sparse.csr_matrix((np.ones(len(loc)), (loc, ids.ravel())), shape=(len(ids), WIDTH))
    check(x.nnz == len(loc), 'Duplicate atom')
    return x


def solve(k, y):
    """Center on the source support of a single atom, not the batch."""
    y = np.column_stack([y, np.roll(y[:, 0], len(k) // 2)])
    mean = k.mean(0)
    a = k - mean[None, :] - mean[:, None] + mean.mean()
    a.flat[::len(a) + 1] += 1.
    coef = np.linalg.solve(a, y - y.mean(0))
    offset = mean @ coef
    check(abs(coef.sum(0)).max() < 1.e-9, 'Intercept')
    check(abs(k @ coef - offset + coef - (y - y.mean(0))).max() < 1.e-10, 'Normal equations')
    return coef, offset


def fit(ids, y):
    check(y.shape == (*ids.shape, 2) and np.isfinite(y).all(), 'Votes')
    x = incidence(ids)
    overlap = (x @ x.T).toarray()
    order = np.argsort(ids.ravel(), kind='stable')
    split = np.flatnonzero(np.diff(ids.ravel()[order])) + 1
    dual = np.zeros((ids.size, 3))
    stat = np.zeros((WIDTH, 4))
    for positions in np.split(order, split):
        atom = ids.ravel()[positions[0]]
        values = y.reshape(-1, 2)[positions]
        stat[atom, 0] = values[:, 0].mean()
        if len(positions) == 1:
            continue
        rows = positions // 64
        k = (overlap[np.ix_(rows, rows)] - 1.) / 63.
        dual[positions], stat[atom, 1:] = solve(k, values)
    weights = []
    for v in dual.T:
        rows = np.repeat(np.arange(len(ids)), 64)
        response = sparse.csr_matrix((v, (rows, ids.ravel())), shape=x.shape)
        w = (response.T @ x).tocsr()
        w.setdiag(0.)
        w.eliminate_zeros()
        w.data /= 63.
        w.sort_indices()
        weights.append(w)
    primary = weights[0]
    size = sum(t.nbytes for t in (primary.indptr, primary.indices, primary.data, stat[:, 1]))
    info = dict(entries=int(primary.nnz), bytes=size, atoms=len(split) + 1, repeated=int((x.sum(0) > 1).sum()))
    return (stat, weights), dual.reshape(*ids.shape, 3), info


def predict(ids, params):
    stat, weights = params
    incidence(ids)
    # Lookup only the current query's ordered pairs, never a source document.
    rows = np.repeat(ids, 64, axis=1)
    cols = np.tile(ids, (1, 64))
    values = []
    for j, w in enumerate(weights):
        v = np.asarray(w[rows.ravel(), cols.ravel()]).reshape(len(ids), 64, 64)
        values.append(v.sum(2) - stat[ids, j + 1])
    context, native, roll = values
    prior = stat[ids, 0]
    return np.stack([context, prior, context + prior, native, roll], axis=1)


def encode(ids, weights, params):
    out = np.concatenate([predict(ids[i:i + 64], params) for i in range(0, len(ids), 64)])
    w = weights.astype(float)
    actions = {}
    for j, key in enumerate(FITS):
        g = np.rint(out[:, j] * 2 ** 32)
        g = np.where(g.any(1, keepdims=True), g, w)
        actions[key] = np.stack([transfer(*a)[0] for a in zip(ids, w, g, strict=True)])
    raw = np.stack([transfer(i, v, v)[0] for i, v in zip(ids, w, strict=True)])
    actions.update(raw=raw, reflect=-raw, base=np.zeros_like(raw), reverse=-actions['context'])
    for key, delta in actions.items():
        if key != 'base':
            check(np.array_equal(abs(delta).sum(1), abs(raw).sum(1)), 'Movement')
        after = w + delta
        check(np.array_equal(after, after.astype('e')) and (after > 0.).all(), 'FP16')
    check(np.array_equal(predict(ids[:1], params), out[:1]), 'Single query')
    return actions, out


def rank(rows, actions):
    steps = np.stack([actions[k] for k in ARMS], axis=1)
    w = rows['qw'].astype(float)
    values = np.stack([metrics(d @ (w[r] + steps[r]).T, g) for r, (d, g) in enumerate(lists(rows))])
    for j, key in enumerate(('accuracy', 'ndcg')):
        cols = [ARMS.index(name) for name in ('base', 'raw', 'reflect')]
        check(np.allclose(values[:, cols, j], rows[key], rtol=0., atol=1.e-12), 'Rank replay')
    means = {}
    for t, k in enumerate(ARMS):
        means[k] = {}
        for j, key in enumerate(FIELDS[:2]):
            v = values[:, t, j]
            means[k][key] = float(v[v >= 0.].mean()) if (v >= 0.).any() else None
    return means, values, steps


def assess(rows, probes, params):
    actions, signals = encode(rows['qi'], rows['qw'], params)
    control, probe = encode(probes['qi'], probes['qw'], params)
    learned, values, steps = rank(rows, actions)
    stats, saved = score(probes, control)
    for k in ARMS:
        learned[k].update({key: stats[k][key] for key in FIELDS[2:]})
    margins = np.stack([saved['margin_' + k] for k in ('context', 'reverse')], axis=1)
    w, p = expected(margins).sum(0)[:2]
    fair = {k: (learned['context'][k] + learned['reverse'][k]) / 2 for k in FIELDS}
    fair.update(wins=float(w), net=float(p))
    learned['fair'] = fair
    gate = {f: all(learned['context'][f] > learned[k][f] + 1.e-12 for k in (*ARMS[1:], 'fair'))
            for f in FIELDS[:4]}
    gate['private'] = learned['context']['private'] >= max(learned[k]['private'] for k in ('base', 'raw'))
    tail = screen(values[:, :1] - values[:, 1:])
    active = np.rint(signals[:, 0] * 2 ** 32) != 0.
    info = dict(active=int(active.sum()), null=int((~active.any(1)).sum()), lower=tail['lower'])
    return learned, gate, info, dict(signals=signals, probe=probe, steps=steps, values=values, **saved)
