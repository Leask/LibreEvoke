"""Decision-focused training on the exact query movement grid."""

import numpy as np

from l1_encode import check
from l1211_separate import expected
from l1216_companions import score
from l1220_pairnoise import grid
from l1251_farvote import screen
from l1268_coordfit import FIELDS, SLOTS, blocks, design, hybrid, rank

ARMS = ('spo', 'ridge', 'spo_b', 'ridge_b', 'extreme', 'raw', 'reflect', 'base', 'reverse')
LIMIT = 96
TOL = .01


def policy(ids, weights):
    n = len(ids)
    w = weights.astype(float)

    def apply(level):
        return grid(ids, w, level[:, :, None])(np.ones(1))

    budget = abs(apply(w)).sum(1, keepdims=True)
    check((budget > 0.).all(), 'No budget')

    def decide(values):
        result = np.empty_like(values)
        for j in range(2):
            result[:, :, j] = apply(values[:, :, j]) / budget
        order = np.lexsort((ids, values[:, :, 2]), axis=1)
        result[:, :, 2] = 0.
        result[np.arange(n), order[:, 0], 2] = -.5
        result[np.arange(n), order[:, -1], 2] = .5
        return result

    return decide


def exchange(slopes, offsets, weight, penalty):
    gram = slopes @ slopes.T / penalty
    grad = offsets - gram @ weight
    for _ in range(1024):
        i = int(grad.argmax())
        j = int(np.where(weight > 0., grad, np.inf).argmin())
        gap = grad[i] - grad[j]
        if gap < 1.e-10:
            break
        curvature = gram[i, i] + gram[j, j] - 2. * gram[i, j]
        step = min(weight[j], gap / curvature) if curvature > 0. else weight[j]
        weight[j] -= step
        weight[i] += step
        grad += step * (gram[:, j] - gram[:, i])
    check((weight >= 0.).all() and abs(weight.sum() - 1.) < 1.e-10, 'Simplex')


def optimize(x, h, decide, limit=LIMIT):
    n, slots, width = x.shape
    penalty = 1. / width
    count = h.shape[2]
    x = x.reshape(-1, width)
    best = decide(h)
    best *= np.any(h != 0., axis=1, keepdims=True)
    # The all-zero support corresponds to selecting the teacher itself.
    slopes = np.zeros((count, limit + 1, width))
    offsets = np.zeros((count, limit + 1))
    weight = np.zeros_like(offsets)
    weight[:, 0] = 1.
    trace = []
    beta = np.zeros((width, count))
    for t in range(1, limit + 1):
        s = (x @ beta).reshape(n, slots, count)
        diff = decide(2. * s - h) - best
        slopes[:, t] = (2. / n) * (x.T @ diff.reshape(-1, count)).T
        offsets[:, t] = -np.einsum('qij,qij->j', h, diff) / n
        reg = .5 * penalty * np.square(beta).sum(0)
        lower = (weight * offsets).sum(1) - reg
        upper = offsets[:, t] + np.einsum('ji,ij->j', slopes[:, t], beta) + reg
        check((upper >= lower - 1.e-10).all() and (upper >= -1.e-10).all(), 'Duality')
        trace.append(np.stack([lower, upper]))
        if t == limit or (upper - lower <= TOL * trace[0][1]).all():
            break
        for j in range(count):
            part = slice(t + 1)
            exchange(slopes[j, part], offsets[j, part], weight[j, part], penalty)
            beta[:, j] = -(weight[j, part] @ slopes[j, part]) / penalty
    check((trace[0][1] > 0.).all(), 'Empty teacher')
    return beta, dict(trace=np.stack(trace), slopes=slopes[:, :t + 1], offsets=offsets[:, :t + 1],
                      weight=weight[:, :t + 1])


def learn(ids, w, bank, y):
    width = bank.shape[1]
    x = np.empty((*ids.shape, width))
    for ix, v, u in blocks(ids, w, bank):
        x[ix] = design(v, u, 'coord')
    gram = x.reshape(-1, width)
    scale = np.sqrt(np.einsum('ij,ij->', gram, gram) / len(gram))
    ys = np.sqrt(np.square(y).mean((0, 1)))
    check(scale > 0. and ys.min() > 0., 'Missing variation')
    h = (y / ys)[:, :, [0, 1, 0]]
    x /= scale
    beta, cert = optimize(x, h, policy(ids, w))
    # The same ridge as L1.268, solved in normalized coordinates.
    normal = gram.T @ gram / len(gram) + np.eye(width) / width
    ridge = np.linalg.solve(normal, gram.T @ h[:, :, :2].reshape(-1, 2) / len(gram))
    params = np.column_stack([beta[:, 0], ridge[:, 0], beta[:, 1], ridge[:, 1], beta[:, 2]])
    params *= ys[[0, 0, 1, 1, 0]] / scale
    trace = cert['trace']
    gap = (trace[-1, 1] - trace[-1, 0]) / trace[0, 1]
    return params, gap, dict(**cert, scale=scale, ys=ys, beta=beta)


def predict(ids, w, bank, params):
    out = np.empty((len(ids), 5, 64))
    for ix, v, u in blocks(ids, w, bank):
        x = design(v, u, 'coord')
        out[ix] = np.einsum('qij,jk->qki', x, params)
    return out


def encode(ids, weights, bank, params):
    w = weights.astype(float)
    out = predict(ids, w, bank, params)
    check(np.array_equal(out[:1], predict(ids[:1], w[:1], bank, params)), 'Singleton')
    levels = [*np.rint(out * 2 ** 32).transpose(1, 0, 2), w]
    moves = {k: grid(ids, w, f[:, :, None])(np.ones(1)) for k, f in zip(ARMS[:6], levels, strict=True)}
    moves.update(reflect=-moves['raw'], base=np.zeros_like(w), reverse=-moves['spo'])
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
    margins = np.stack([saved['margin_' + k] for k in ('spo', 'reverse')], axis=1)
    wins, net = expected(margins).sum(0)[:2]
    learned['fair'] = {f: .5 * (learned['spo'][f] + learned['reverse'][f]) for f in FIELDS}
    learned['fair'].update(wins=float(wins), net=float(net))
    main = learned['spo']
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
