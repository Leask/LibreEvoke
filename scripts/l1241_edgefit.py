"""Fit one exact signed relocation per query without a target slate."""

import numpy as np
from scipy.stats import rankdata

from l1_encode import check
from l1211_separate import evidence
from l1216_companions import score, transfer
from l1238_opensignal import geometry

LEARNED = ('smooth', 'hard', 'native', 'donor')
ARMS = (*LEARNED, 'heaviest', 'raw', 'base')
FIELDS = ('wins', 'net', 'private', 'repairs', 'loss', 'moved')
GRID = 2 ** 32
DIM = 14


def candidates(ids, w):
    raw = transfer(ids, w, w)[0]
    cap, bins = geometry(w, raw)
    valid = (raw[:, None] != 0.) & (bins[None, :] > 0) & (abs(raw[:, None]) <= cap[None, :])
    i, j = np.where(valid)
    check(len(i) > 0, 'Empty assignment')
    order = np.lexsort((ids[j], ids[i]))
    i, j = i[order], j[order]
    ranks = (rankdata(w) - .5) / len(w) - .5
    a, b = ranks[i], ranks[j]
    amount = raw[i] / abs(raw).max()
    sign = np.sign(amount)
    c = cap / cap.max()
    use = abs(raw[i]) / cap[j]
    x = np.column_stack([np.ones(len(i)), sign, amount, abs(amount), a, b, a * b, b * b,
                         c[i], c[j], use, amount * (b - a), amount * use, b * use])
    return raw, i, j, x


def responses(origin, change, partner, hard=False):
    """Conditional W+P change with opposite query fixed at raw."""
    radius = abs(change).max(0)

    def win(m):
        if hard:
            return (m > 0.).astype(float)
        return np.clip(.5 + .5 * m / np.where(radius > 0., radius, 1.), 0., 1.)

    plus = win(origin + change) - win(origin)
    minus = win(-origin - change) - win(-origin)
    shared = 2 * (partner > 0.) * plus[:, 0] - (partner < 0.) * minus[:, 0]
    return (shared + plus[:, 1:].mean(1)) / 3.


def average(i, v):
    return (np.bincount(i, weights=v) / np.maximum(1, np.bincount(i)))[i]


def contrasts(data):
    w, ids, other, main = evidence(data)
    y = np.column_stack([data['target'], -data['target']]).reshape(-1, 1)
    gap = np.concatenate([(main * y)[:, None, :], other * data['labels'][:, :, None]], axis=1)
    raw = np.stack([transfer(j, v, v)[0] for j, v in zip(ids, w, strict=True)])
    origin = (gap * (w + raw)[:, None, :]).sum(2)
    return w, ids, gap, origin


def fit(source):
    w, ids, gap, origin = contrasts(source)
    lhs = np.eye(DIM)
    rhs = np.zeros((DIM, len(LEARNED)))
    active = np.zeros(len(LEARNED), dtype=int)
    count = 0
    for q, (a, v) in enumerate(zip(ids, w, strict=True)):
        raw, i, j, x = candidates(a, v)
        m = origin[q]
        partner = origin[q ^ 1, 0]
        delta = (gap[q][:, j] - gap[q][:, i]).T * raw[i, None]
        orient = np.where(m >= 0., 1., -1.)
        orient[0] = 1. if m[0] + partner >= 0. else -1.
        u = responses(m, delta, partner)
        target = np.column_stack([u, responses(m, delta, partner, True),
                                  responses(m * orient, delta * orient, partner * orient[0]), average(i, u)])
        lhs += x.T @ x / len(i)
        rhs += x.T @ target / len(i)
        active += (target != 0.).any(0)
        count += len(i)
    params = np.linalg.solve(lhs, rhs)
    check(np.max(abs(lhs @ params - rhs)) < 1.e-10, 'Solve')
    return params, dict(active=active.tolist(), edges=count, lhs=lhs.tolist(), rhs=rhs.tolist())


def encode(ids, w, params):
    out = {k: [] for k in ARMS}
    for a, v in zip(ids, w, strict=True):
        raw, i, j, x = candidates(a, v)
        priorities = x @ params
        priorities[:, -1] = average(i, priorities[:, -1])
        for key, value in zip(LEARNED, priorities.T, strict=True):
            pred = np.rint(value * GRID)
            idx = np.argmax(pred)
            step = raw.copy()
            if pred[idx] > 0.:
                step[j[idx]], step[i[idx]] = step[i[idx]], 0.
            out[key].append(step)
        choice = np.lexsort((a[i], -abs(raw[i]), a[j], -v[j]))[0]
        step = raw.copy()
        step[j[choice]], step[i[choice]] = step[i[choice]], 0.
        out['heaviest'].append(step)
        out['raw'].append(raw)
        out['base'].append(np.zeros_like(raw))
    steps = {k: np.stack(v) for k, v in out.items()}
    for key, values in steps.items():
        if key != 'base':
            check(np.array_equal(np.sort(values), np.sort(steps['raw'])), 'Mass')
        check(np.array_equal(w + values, (w + values).astype('e')) and (w + values > 0.).all(), 'FP16')
    return steps


def matched(data, step):
    w, ids, gap, origin = contrasts(data)
    probs = []
    for q, v in enumerate(step):
        raw, i, j, _ = candidates(ids[q], w[q])
        donor = np.flatnonzero((v == 0.) & (raw != 0.))
        if len(donor):
            src = donor.item()
            dst = j[i == src]
            m = origin[q] + raw[src] * (gap[q][:, dst] - gap[q][:, src, None]).T
        else:
            check(np.array_equal(v, raw), 'Unrecognized step')
            m = origin[q:q + 1]
        probs.append([(m[:, 0] > 0.).mean(), (m[:, 0] < 0.).mean(), (m[:, 1:] > 0.).sum() / len(m)])
    p = np.stack(probs)
    wins, losses = p[:, :2].reshape(-1, 2, 2).prod(1).sum(0)
    return dict(wins=float(wins), net=float(wins - losses), private=float(p[:, 2].sum()))


def evaluate(data, params):
    ids, w = data['qi'], data['qw'].astype(float)
    steps = encode(ids, w, params)
    for q in (0, len(w) - 1):
        replay = encode(ids[q:q + 1], w[q:q + 1], params)
        check(all(np.array_equal(v[q], replay[k][0]) for k, v in steps.items()), 'Single')
    stats, arrays = score(data, steps)
    for key, s in stats.items():
        s['moved'] = int((steps[key] != steps['raw']).any(1).sum()) if key != 'base' else 0
    control = matched(data, steps['smooth'])
    all_refs = [v for k, v in stats.items() if k != 'smooth'] + [control]
    target = stats['smooth']
    ranking = all(target[k] > v[k] for v in all_refs for k in ('wins', 'net'))
    retained = target['private'] >= max(stats[k]['private'] for k in ('base', 'raw'))
    saved = {k: x.reshape(len(w) // 2, 2, -1) for k, x in arrays.items()}
    return dict(learned=stats, matched=control, ranking=ranking, retained=retained), saved
