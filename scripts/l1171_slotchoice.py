"""Learn one signed document action, including abstention."""

import numpy as np
from scipy.optimize import minimize

from l1_encode import check
from l1164_radial import ARMS as PRIOR
from l1169_slotbounds import capacity, guards, inward, lookup
from l1170_slotpack import pack, plans

SEED = 117101
REG = .01
NEW = ('choice', 'scramble', 'flip_choice', 'peak_choice', 'forced_choice')
ARMS = (*PRIOR, *NEW)


def labels(doc, keys, q, take, tasks, scores, ref):
    view = lookup(q, doc, keys, take)
    cap = capacity(view, guards(tasks, scores))
    rows = tasks['dual']
    moves, cert = pack(plans(keys, rows, scores, view, cap)['fixed'])
    check(len(moves) == ref['moves'] and len(cert) == ref['certified'], 'Teacher drift')
    ids = np.unique(keys[rows[cert], 1])
    check(not np.intersect1d(ids, keys[take, 1]).size, 'Held teacher item')
    rank, sign = np.zeros((2, len(ids)), int)
    for i, atom, direction, _ in moves:
        sl = slice(doc.indptr[i], doc.indptr[i + 1])
        j = np.searchsorted(ids, i)
        check(ids[j] == i and sign[j] == 0, 'Multiple actions')
        order = np.lexsort((doc.indices[sl], -doc.data[sl]))
        rank[j] = np.flatnonzero(doc.indices[sl][order] == atom).item()
        sign[j] = direction
    return ids, rank, sign


def permute(width, rank, sign, rng):
    p = rng.permutation(len(width))
    out = np.floor((rank[p] + .5) / width[p] * width).astype(int)
    return np.where(sign[p] == 0, 0, out), sign[p]


def corpus(doc, q, keys):
    docs = np.unique(keys[:, 1])
    queries = q[np.unique(keys[:, 0])].astype(float)
    df = np.bincount(doc[docs].indices, minlength=q.shape[1])
    qf = np.bincount(queries.indices, minlength=q.shape[1])
    mass = np.asarray(queries.sum(0)).ravel()
    return np.log1p(np.c_[df, qf, mass])


def features(doc, ids, freq, norm=None):
    sub = doc[ids]
    width = np.diff(sub.indptr).astype(np.int64)
    check((width > 0).all() and (sub.data > 0.).all(), 'Empty posting')
    row = np.repeat(np.arange(len(ids)), width)
    order = np.lexsort((sub.indices, -sub.data, row))
    atom, w = sub.indices[order], sub.data[order].astype(float)
    start = sub.indptr[:-1].astype(np.int64)
    rank = np.arange(len(w)) - start[row]
    mag = np.sqrt(np.add.reduceat(w ** 2, start))
    raw = np.c_[np.log(w), np.log1p(rank), np.log(w / w[start[row]]),
                np.log(mag[row]), np.log(width[row]), freq[atom]]
    if norm is None:
        norm = np.stack([raw.mean(0), raw.std(0).clip(min=1.e-6)])
    x = (raw - norm[0]) / norm[1]
    x = np.c_[np.ones(len(x)), x, x[:, :1] * x[:, -3:]]
    return (x, start, row, width), atom, w, norm


def objective(beta, block, rank, sign):
    x, start, row, width = block
    active = np.flatnonzero(sign)
    index = start[active] + rank[active]
    side = (sign[active] < 0).astype(int)
    logits = x @ beta.reshape(-1, 2) - np.log(2 * width[row, None])
    shift = np.maximum(0., np.maximum.reduceat(logits.max(1), start))
    mass = np.exp(logits - shift[row, None])
    denom = np.exp(-shift) + np.add.reduceat(mass.sum(1), start)
    loss = (shift + np.log(denom)).sum() - logits[index, side].sum()
    grad = mass / denom[row, None]
    grad[index, side] -= 1.
    penalty = REG * beta
    return (loss / len(start) + .5 * beta @ penalty,
            (x.T @ grad).ravel() / len(start) + penalty)


def fit(block, rank, sign):
    result = minimize(objective, np.zeros(2 * block[0].shape[1]), args=(block, rank, sign),
                      method='L-BFGS-B', jac=True, options=dict(gtol=1.e-7, ftol=1.e-12, maxiter=120))
    check(result.success and np.isfinite(result.x).all(), str(result.message))
    return result.x.reshape(-1, 2), dict(loss=float(result.fun), steps=int(result.nit))


def predict(block, beta):
    x, start, row, width = block
    score = x @ beta
    value = score.max(1)
    peak = np.maximum.reduceat(value, start)
    pos = np.minimum.reduceat(np.where(value == peak[row], np.arange(len(row)), len(row)), start)
    sign = 1 - 2 * score[pos].argmax(1)
    mass = np.add.reduceat(np.exp(score - peak[row, None]).sum(1), start)
    log_odds = peak + np.log(mass / (2 * width))
    return pos - start, sign, log_odds > 0.


def imitation(rank, sign, pred):
    pick, direction, gate = pred
    active = sign != 0
    right = active & (direction == sign)
    hit = active & (pick == rank)
    return dict(labels=len(sign), active=int(active.sum()), kept=int((~active & ~gate).sum()),
                sign=int(right.sum()), slot=int(hit.sum()), joint=int((right & hit).sum()),
                exact=int((right & hit & gate).sum()), acted=int(gate.sum()))


def encode(doc, ids, freq, norm, beta, ctrl):
    out = {k: doc.copy() for k in NEW}
    count = {k: [0, 0] for k in NEW}
    for i in range(0, len(ids), 512):
        chunk = ids[i:i + 512]
        block, atom, w, _ = features(doc, chunk, freq, norm)
        rank, sign, gate = predict(block, beta)
        policies = dict(choice=(rank, sign, gate), scramble=predict(block, ctrl),
                        flip_choice=(rank, -sign, gate), peak_choice=(rank * 0, sign, gate),
                        forced_choice=(rank, sign, np.ones(len(rank), bool)))
        for k, (r, s, g) in policies.items():
            target = (block[1] + r)[g]
            if len(target):
                old = w[target]
                step = inward(old, np.inf, s[g])
                check((step > 0.).all(), 'Zero step')
                out[k][chunk[g], atom[target]] = old + step * s[g]
            count[k][0] += int(g.sum())
            count[k][1] += int((g & (s == 1)).sum())
    for mat in out.values():
        check(np.array_equal(mat.indptr, doc.indptr) and np.array_equal(mat.indices, doc.indices), 'Posting layout')
        check((mat.data > 0.).all() and np.array_equal(mat.data, mat.data.astype('e')), 'FP16')
    return out, count


def screen(table):
    a = table['dual']['arms']
    gate = {k: bool(np.all(np.array(a['choice']) > np.array(a[k]) + 1.e-12))
            for k in a if k != 'choice'}
    for task in ('agree', 'ordinary'):
        w = table[task]['arms']
        gate[task] = all(bool((np.asarray(w['choice'][0]) + 1.e-12 >= w[k][0]).all())
                         for k in ('lexical', 'live', 'soft'))
    return gate
