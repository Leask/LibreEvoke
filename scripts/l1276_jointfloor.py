"""Estimate the attainable joint fraction of two convex improvements."""

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp

from l1_encode import check
from l1211_separate import evidence, expected
from l1216_companions import score
from l1220_pairnoise import grid
from l1251_farvote import screen
from l1268_coordfit import FIELDS, SLOTS, blocks, hybrid, rank
from l1274_setrank import LIMIT, TOL, objective, pack
from l1275_rankbands import angular, features

ARMS = ('joint', 'duals', 'average', 'shuffle', 'bands', 'raw', 'reflect', 'base', 'reverse')
SEED = 127601
GAP = 1.e-5
WIDTH = 6


def basis(ids, w, bank):
    x = np.empty((*ids.shape, WIDTH))
    for ix, v, _ in blocks(ids, w, bank):
        x[ix] = angular(ids[ix], w[ix], v)[0]
    return x


def paired(beta, m, x):
    slopes = m + x @ beta
    logits = np.column_stack([np.zeros(len(m)), -slopes])
    value = logsumexp(logits, axis=1)
    p = np.exp(-slopes - value[:, None])
    grad = -np.einsum('ij,ijk->k', p, x) / len(m)
    return value.mean() + .5 * beta @ beta / WIDTH, grad + beta / WIDTH


def contrasts(probes, bank, scale):
    w, ids, _, d = evidence(probes)
    m = np.einsum('ij,ij->i', w, d).reshape(-1, 2)
    temp = np.sqrt(np.square(m).mean())
    check(temp > 0., 'Null margins')
    x = np.einsum('ij,ijk->ik', d, basis(ids, w, bank)).reshape(-1, 2, WIDTH)
    return m / temp, x * (scale / temp), temp


def orient(m, x, target):
    sign = np.column_stack([target, -target])
    return m * sign, x * sign[:, :, None]


def optimum(loss):
    zero = np.zeros(WIDTH)
    start, base = loss(zero)
    res = minimize(loss, zero, method='L-BFGS-B', jac=True,
                   options=dict(maxiter=LIMIT, ftol=1.e-13, gtol=1.e-8))
    gain = float(start - res.fun)
    bound = float(.5 * WIDTH * res.jac @ res.jac)
    check(np.isfinite(gain) and gain > 0., 'No drop')

    def fraction(beta):
        value, grad = loss(beta)
        return (start - value) / gain, -grad / gain

    info = dict(start=float(start), gain=gain, bound=bound, certified=bound <= gain * TOL)
    return res.x, base, fraction, info


def ceiling(values, grads, mu):
    """An upper bound holds at every mixture, including the endpoints."""
    def bound(t):
        w = np.array([t, 1. - t])
        grad = w @ grads
        return w @ values + .5 * grad @ grad / (w @ mu)

    res = minimize_scalar(bound, bounds=(0., 1.), method='bounded',
                          options={'xatol': 1.e-13})
    return min((float(bound(t)), float(t)) for t in (0., res.x, 1.))


def solve(left, right, joint):
    _, g, a, first = left
    _, h, b, second = right
    mu = 1. / (WIDTH * np.array([first['gain'], second['gain']]))
    cosine = float((g @ h) / (np.linalg.norm(g) * np.linalg.norm(h)))

    def evaluate(z):
        r, dr = a(z)
        s, ds = b(z)
        return np.array([r, s]), np.stack([dr, ds])

    # Coordinates of order one even when attainable gains are tiny.
    unit = np.sqrt(2. / mu.mean())

    def evaluate_scaled(z):
        v, grad = evaluate(unit * z[:-1])
        return v - z[-1], np.column_stack([unit * grad, -np.ones(2)])

    if joint:
        constraints = dict(type='ineq', fun=lambda z: evaluate_scaled(z)[0],
                           jac=lambda z: evaluate_scaled(z)[1])
        cost = np.r_[np.zeros(WIDTH), -1.]
        res = minimize(lambda z: (cost @ z, cost), np.zeros_like(cost), method='SLSQP',
                       constraints=constraints, jac=True, options=dict(maxiter=LIMIT, ftol=1.e-11))
        beta = unit * res.x[:-1]
    else:
        def mean_loss(z):
            v, grad = evaluate(unit * z)
            return -v.mean(), -unit * grad.mean(0)

        res = minimize(mean_loss, np.zeros(WIDTH), method='L-BFGS-B', jac=True,
                       options=dict(maxiter=LIMIT, ftol=1.e-13, gtol=1.e-8))
        beta = unit * res.x
    values, grads = evaluate(beta)
    if joint:
        top, weight = ceiling(values, grads, mu)
        value = values.min()
    else:
        direction = grads.mean(0)
        value = values.mean()
        top = value + .5 * direction @ direction / mu.mean()
        weight = .5
    gap = float(top - value)
    check(np.isfinite(gap) and gap >= -1.e-10, 'Invalid certificate')
    return beta, dict(fractions=values.tolist(), upper=float(top), weight=weight,
                      cosine=cosine, gap=gap, certified=gap <= GAP)


def learn(rows, mix, probes, bank):
    groups = [(x[:, :, :WIDTH], s, mask, mask) for x, s, mask in features(rows, mix, bank)]
    x, batch, norm, temp, total = pack(groups)
    scale = temp / norm
    m, pair, temp_b = contrasts(probes, bank, scale)
    target = probes['target']
    alt = np.random.default_rng(SEED).permutation(target)
    check(not np.array_equal(target, alt), 'No shuffle')
    primal = optimum(lambda z: objective(z, x, batch, 'set', total))
    direct = orient(m, pair, target)
    null = orient(m, pair, alt)
    factual = optimum(lambda z: paired(z, *direct))
    permuted = optimum(lambda z: paired(z, *null))
    joint, stats = solve(primal, factual, True)
    average, mean = solve(primal, factual, False)
    shuffle, control = solve(primal, permuted, True)
    params = np.column_stack([joint, factual[0], average, shuffle, primal[0]]) * scale
    fits = dict(joint=stats, average=mean, shuffle=control, bands=primal[3],
                duals=factual[3], null=permuted[3])
    return params, dict(fits=fits, usable=total, norm=float(norm),
                        temp=float(temp), paired_temp=float(temp_b))


def predict(ids, w, bank, params):
    return np.einsum('qij,jt->qti', basis(ids, w, bank), params)


def on_source(probes, bank, params):
    moves, _ = encode(probes['qi'], probes['qw'], bank, params)
    return score(probes, moves)[0]


def encode(ids, weights, bank, params):
    w = weights.astype(float)
    out = predict(ids, w, bank, params)
    check(np.array_equal(out[:1], predict(ids[:1], w[:1], bank, params)), 'Singleton')
    binned = np.rint(out * 2 ** 32)
    fixed = np.ptp(binned, axis=2) == 0.
    levels = [*np.where(fixed[:, :, None], w[:, None], binned).transpose(1, 0, 2), w]
    moves = {k: grid(ids, w, f[:, :, None])(np.ones(1)) for k, f in zip(ARMS[:6], levels, strict=True)}
    moves.update(reflect=-moves['raw'], base=np.zeros_like(w), reverse=-moves['joint'])
    for k, delta in moves.items():
        after = w + delta
        check((after > 0.).all() and np.array_equal(after, after.astype('e')), 'Positive FP16')
        check((abs(delta) <= .25 * w).all() and not delta.sum(1).any(), 'Capacity')
        if k != 'base':
            check(np.array_equal(abs(delta).sum(1), abs(moves['raw']).sum(1)), 'Equal cost')
    return moves, out


def training(rows, mix, bank, params):
    moves, _ = encode(rows['qi'], rows['qw'], bank, params)
    _, _, steps = rank(rows, dict(zip(SLOTS, moves.values(), strict=True)))
    delta = hybrid(rows, steps, mix).mean(0).transpose(1, 0, 2)
    return {k: v.reshape(-1).tolist() for k, v in zip(ARMS, delta, strict=True)}


def evaluate(data, probes, mixture, bank, params):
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
    margins = np.stack([saved['margin_' + k] for k in ('joint', 'reverse')], axis=1)
    wins, net = expected(margins).sum(0)[:2]
    learned['fair'] = {f: .5 * (learned['joint'][f] + learned['reverse'][f]) for f in FIELDS}
    learned['fair'].update(wins=float(wins), net=float(net))
    main = learned['joint']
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
