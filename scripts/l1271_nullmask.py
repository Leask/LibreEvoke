"""Distinguish zero evidence from a strong zero preference."""

import numpy as np

from l1_encode import check
from l1211_separate import expected
from l1216_companions import score
from l1220_pairnoise import grid
from l1251_farvote import screen
from l1268_coordfit import FIELDS, SLOTS, blocks, design, hybrid, rank
from l1270_movespo import exchange, predict

ARMS = ('skip', 'ridge', 'full', 'ridge_b', 'skip_b', 'raw', 'reflect', 'base', 'reverse')
LIMIT = 256
TOL = .25


def oracle(ids, weights):
    w = weights.astype(float)

    def choose(z):
        return grid(ids, w, z[:, :, None])(np.ones(1))

    budget = abs(choose(w)).sum(1, keepdims=True)
    check((budget > 0.).all(), 'Budget')

    def decide(z):
        return np.stack([choose(f) / budget for f in z.transpose(2, 0, 1)], axis=2)

    return decide


def prepare(h, decide):
    active = np.any(h[:, :, 0] != 0., axis=1)
    keep = np.column_stack([active, np.ones_like(active), active])
    best = decide(h) * np.any(h != 0., axis=1, keepdims=True)
    return best, keep


def optimize(x, h, decide, limit=LIMIT):
    n, slots, width = x.shape
    penalty = 1. / width
    count = h.shape[2]
    x = x.reshape(-1, width)
    best, keep = prepare(h, decide)
    slopes = np.zeros((count, limit + 1, width))
    offsets = np.zeros((count, limit + 1))
    weight = np.zeros_like(offsets)
    weight[:, 0] = 1.
    trace = []
    beta = np.zeros((width, count))
    incumbent = beta.copy()
    primal = np.full(count, np.inf)
    at = np.zeros(count, dtype=int)
    for t in range(1, limit + 1):
        s = (x @ beta).reshape(n, slots, count)
        diff = (decide(2. * s - h) - best) * keep[:, None]
        slopes[:, t] = (2. / n) * (x.T @ diff.reshape(-1, count)).T
        offsets[:, t] = -np.einsum('qij,qij->j', h, diff) / n
        reg = .5 * penalty * np.square(beta).sum(0)
        lower = (weight * offsets).sum(1) - reg
        upper = offsets[:, t] + np.einsum('ji,ij->j', slopes[:, t], beta) + reg
        update = upper < primal
        primal[update] = upper[update]
        incumbent[:, update] = beta[:, update]
        at[update] = t
        check((primal >= lower - 1.e-10).all() and (primal >= -1.e-10).all(), 'Duality')
        trace.append(np.stack([lower, upper]))
        descent = trace[0][1] - primal
        resolved = (descent > 0.) & (primal - lower <= TOL * descent)
        if t == limit or resolved.all():
            break
        for j in range(count):
            part = slice(t + 1)
            exchange(slopes[j, part], offsets[j, part], weight[j, part], penalty)
            beta[:, j] = -(weight[j, part] @ slopes[j, part]) / penalty
    check((trace[0][1] > 0.).all(), 'Empty teacher')
    s = (x @ incumbent).reshape(n, slots, count)
    silent = (~keep[:, 0])[:, None]
    extra = float((2. * s[:, :, 0] * decide(s)[:, :, 0] * silent).sum() / n)
    return incumbent, dict(trace=np.stack(trace), slopes=slopes[:, :t + 1], offsets=offsets[:, :t + 1],
                           weight=weight[:, :t + 1], final=beta, at=at, penalty=extra)


def learn(ids, w, bank, y):
    width = bank.shape[1]
    x = np.empty((*ids.shape, width))
    for ix, v, u in blocks(ids, w, bank):
        x[ix] = design(v, u, 'coord')
    gram = x.reshape(-1, width)
    scale = np.sqrt(np.einsum('ij,ij->', gram, gram) / len(gram))
    ys = np.sqrt(np.square(y).mean((0, 1)))
    check(scale > 0. and ys.min() > 0., 'Missing variation')
    h = (y / ys)[:, :, [0, 0, 1]]
    x /= scale
    beta, cert = optimize(x, h, oracle(ids, w))
    # The same ridge as L1.268, solved in normalized coordinates.
    normal = gram.T @ gram / len(gram) + np.eye(width) / width
    ridge = np.linalg.solve(normal, gram.T @ h[:, :, [0, 2]].reshape(-1, 2) / len(gram))
    params = np.column_stack([beta[:, 0], ridge[:, 0], beta[:, 1], ridge[:, 1], beta[:, 2]])
    params *= ys[[0, 0, 0, 1, 1]] / scale
    trace = cert['trace']
    primal = trace[:, 1].min(0)
    lower = trace[-1, 0]
    zero = trace[0, 1]
    descent = zero - primal
    check(abs(zero[0] - zero[1]) < 1.e-10, 'Shared reference')
    gap = np.divide(primal - lower, descent, out=np.full(3, -1.), where=descent > 0.)
    info = dict(gap=gap.tolist(), zero=zero.tolist(), lower=lower.tolist(), upper=primal.tolist(),
                rounds=len(trace), best=cert['at'].tolist(), penalty=cert['penalty'])
    return params, info, dict(**cert, scale=scale, ys=ys, beta=beta)


def encode(ids, weights, bank, params):
    w = weights.astype(float)
    out = predict(ids, w, bank, params)
    check(np.array_equal(out[:1], predict(ids[:1], w[:1], bank, params)), 'Singleton')
    binned = np.rint(out * 2 ** 32)
    fixed = np.ptp(binned, axis=2) == 0.
    levels = [*np.where(fixed[:, :, None], w[:, None], binned).transpose(1, 0, 2), w]
    moves = {k: grid(ids, w, f[:, :, None])(np.ones(1)) for k, f in zip(ARMS[:6], levels, strict=True)}
    moves.update(reflect=-moves['raw'], base=np.zeros_like(w), reverse=-moves['skip'])
    for k, delta in moves.items():
        after = w + delta
        check((after > 0.).all() and np.array_equal(after, after.astype('e')), 'Positive FP16')
        check((abs(delta) <= .25 * w).all() and not delta.sum(1).any(), 'Capacity')
        if k != 'base':
            check(np.array_equal(abs(delta).sum(1), abs(moves['raw']).sum(1)), 'Equal cost')
    return moves, out


def value(rows, y, bank, params):
    ids, w = rows['qi'], rows['qw'].astype(float)
    h = y[:, :, 0]
    direct = grid(ids, w, np.rint(h[:, :, None] * 2 ** 32))(np.ones(1))
    den = (h * direct).sum()
    check(den > 0., 'Reference')
    moves, _ = encode(ids, w, bank, params)
    return {k: float((h * d).sum() / den) for k, d in moves.items()}


def assess(data, probes, bank, params, mixture):
    moves, signals = encode(data['qi'], data['qw'], bank, params)
    control, probe = encode(probes['qi'], probes['qw'], bank, params)
    layout = dict(zip(SLOTS, ARMS, strict=True))
    old, values, steps = rank(data, {k: moves[v] for k, v in layout.items()})
    learned = {v: old[k] for k, v in layout.items()}
    diff = hybrid(data, steps, mixture)
    summary = diff.mean(0).transpose(1, 0, 2).reshape(len(ARMS), 4)
    stats, saved = score(probes, control)
    for t, k in enumerate(ARMS):
        learned[k].update({key: stats[k][key] for key in FIELDS[2:5]})
        learned[k].update(dict(zip(FIELDS[5:], summary[t].tolist(), strict=True)))
    margins = np.stack([saved['margin_' + k] for k in ('skip', 'reverse')], axis=1)
    wins, net = expected(margins).sum(0)[:2]
    learned['fair'] = {f: .5 * (learned['skip'][f] + learned['reverse'][f]) for f in FIELDS}
    learned['fair'].update(wins=float(wins), net=float(net))
    main = learned['skip']
    gate = {f: all(main[f] > learned[k][f] + 1.e-12 for k in (*ARMS[1:], 'fair'))
            for f in (*FIELDS[2:4], *FIELDS[5:])}
    gate['private'] = main['private'] >= max(learned[k]['private'] for k in ('base', 'raw'))
    gate['pure'] = all(main[f] >= learned['base'][f] for f in FIELDS[:2])
    tests = []
    for cell in diff.transpose(1, 0, 2, 3):
        fair = .5 * (cell[:, :1] + cell[:, -1:])
        tests.append(screen(cell[:, :1] - np.concatenate([cell[:, 1:], fair], axis=1)))
    gate['screen'] = all(t['passed'] for t in tests)
    return learned, gate, tests, dict(signals=signals, probe=probe, steps=steps, values=values, diff=diff, **saved)
