"""Maximize the minimum improvement on a common ray, not a common point."""

import numpy as np
from scipy.optimize import minimize

from l1_encode import check
from l1211_separate import evidence
from l1220_pairnoise import grid
from l1246_intervene import lists
from l1274_setrank import conditional, objective, pack
from l1275_rankbands import features
from l1276_jointfloor import (
    GAP, LIMIT, SEED, WIDTH, basis, contrasts, optimum, orient, paired, solve,
)


def certify(points, values, grads, mu):
    """One of the two opposite normals must be nonpositive on a ray."""
    a, b = grads
    den = a @ a
    ratio = max(0., -(a @ b) / den) if den else 0.
    h = np.stack([a, -ratio * a])
    error = np.square(grads - h).sum(1) / (2. * mu)
    return float(np.max(values - (h * points).sum(1) + error))


def ray(left, right):
    ua, ub = np.linalg.norm(left[0]), np.linalg.norm(right[0])
    check(min(ua, ub) > 0., 'No radius')
    mu = 1. / (WIDTH * np.array([left[3]['gain'], right[3]['gain']]))

    def evaluate(z):
        v = z[:WIDTH]
        alpha = ub * z[-2]
        first, ga = left[2](ua * v)
        second, gb = right[2](alpha * v)
        grad = np.stack([np.r_[ua * ga, 0., -1.], np.r_[alpha * gb, ub * (v @ gb), -1.]])
        return np.array([first, second]) - z[-1], grad

    start = .5 * (left[0] / ua + right[0] / ub)
    cost = np.r_[np.zeros(WIDTH + 1), -1.]
    constraints = dict(type='ineq', fun=lambda z: evaluate(z)[0], jac=lambda z: evaluate(z)[1])
    bounds = [(None, None)] * WIDTH + [(.001, 1000.), (None, None)]
    res = minimize(lambda z: (cost @ z, cost), np.r_[start, 1., 0.], method='SLSQP',
                   jac=True, bounds=bounds, constraints=constraints, options=dict(maxiter=LIMIT, ftol=1.e-12))
    beta = res.x[:WIDTH] * ua
    ratio = float(res.x[-2] * ub / ua)
    alpha = beta * ratio
    a, ga = left[2](beta)
    b, gb = right[2](alpha)
    vals = np.array([a, b])
    top = certify(np.stack([beta, alpha]), vals, np.stack([ga, gb]), mu)
    gap = float(top - vals.min())
    check(np.isfinite(gap) and gap >= -1.e-9 and ratio > 0., 'Invalid bound')
    return beta, dict(fractions=vals.tolist(), gap=gap, upper=top, ratio=ratio,
                      steps=int(res.nit), certified=gap <= GAP)


def allocations(rows, bank, params, ratio):
    ids, w = rows['qi'], rows['qw'].astype(float)
    x = basis(ids, w, bank)
    level = np.einsum('qij,j->qi', x, params[:, 0])
    alternate = np.einsum('qij,j->qi', x, ratio * params[:, 0])
    check(np.allclose(alternate, ratio * level, rtol=1.e-11, atol=1.e-13), 'Different ray')
    # Ignore only comparisons at roundoff in the order check.
    ix = np.argsort(level, axis=1)
    check((np.diff(np.take_along_axis(alternate, ix, axis=1), axis=1) >= -1.e-12).all(), 'Order')

    def move(p):
        bins = np.rint(p * 2 ** 32)
        active = np.ptp(bins, axis=1)[:, None] > 0.
        return grid(ids, w, np.where(active, bins, w)[:, :, None])(np.ones(1))

    step = move(level)
    return step, int(np.any(step != move(alternate), axis=1).sum())


def actual_list(rows, mix, delta, temp):
    lex, scale, _ = mix
    groups = {}
    offset = 0
    for i, (d, g) in enumerate(lists(rows)):
        end = offset + len(g)
        mask = g == 3
        if 0 < mask.sum() < len(g):
            s = (d @ (rows['qw'][i] + delta[i]))[:, None] + lex[offset:end] * scale.mean(0)
            groups.setdefault(len(g), []).extend([(v / temp, mask) for v in s.T])
        offset = end
    check(offset == len(lex), 'Alignment')
    numerator, denominator = 0., 0
    for group in groups.values():
        s, m = map(np.stack, zip(*group, strict=True))
        numerator += conditional(s, m)[0].sum()
        denominator += len(group)
    return float(numerator / denominator)


def audit(rows, mix, probes, bank, params, info):
    fits = info['fits']
    ratio = fits['joint']['ratio']
    a, count_a = allocations(rows, bank, params, ratio)
    b, count_b = allocations(probes, bank, params, ratio)
    w, _, _, d = evidence(probes)
    margins = ((w + b) * d).sum(1).reshape(-1, 2) / info['paired_temp']
    target = probes['target']
    signed = np.column_stack([target, -target]) * margins
    list_loss = actual_list(rows, mix, a, info['temp'])
    dual_loss = float(np.logaddexp(0., np.logaddexp(*(-signed).T)).mean())
    data = [fits['bands']['start'] - list_loss, fits['duals']['start'] - dual_loss]
    return dict(drops=data, changed=[count_a, count_b])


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
    joint, stats = ray(primal, factual)
    common, point = solve(primal, factual, True)
    shuffle, control = ray(primal, permuted)
    params = np.column_stack([joint, factual[0], common, shuffle, primal[0]]) * scale
    fits = dict(joint=stats, average=point, shuffle=control, bands=primal[3],
                duals=factual[3], null=permuted[3])
    cost = float(.5 * joint @ joint / WIDTH)
    a = primal[3]['gain'] * stats['fractions'][0] + cost
    b = factual[3]['gain'] * stats['fractions'][1] + cost * stats['ratio'] ** 2
    shared = factual[3]['gain'] * factual[2](joint)[0] + cost
    info = dict(fits=fits, usable=total, norm=float(norm), temp=float(temp),
                paired_temp=float(temp_b), separate=[a, b], common=[a, float(shared)])
    info['action'] = audit(rows, mix, probes, bank, params, info)
    return params, info
