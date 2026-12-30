"""Test gradient parity and attainable masks independently on source data."""

import numpy as np

from l1_encode import check
from l1211_separate import evidence
from l1220_pairnoise import grid
from l1274_setrank import objective, pack
from l1275_rankbands import features
from l1276_jointfloor import SEED, WIDTH, contrasts, optimum, orient, paired
from l1277_rayfloor import audit, ray
from l1278_winledger import invariant


def reachable(probes):
    weights, ids, _, d = evidence(probes)
    d = d * np.column_stack([probes['target'], -probes['target']]).reshape(-1, 1)
    before = (weights * d).sum(1).reshape(-1, 2)
    step = grid(ids, weights, d[:, :, None])(np.ones(1))
    radius = (d * step).sum(1).reshape(-1, 2)
    keep = ~invariant(before, radius)
    check(np.array_equal(keep, ~invariant(-before, radius)), 'Mask parity')
    check(keep.any() and not keep.all(), 'Uninformative mask')
    return keep


def centered(m, x, target, odd):
    data = orient(m, x, target)
    bias = np.zeros(WIDTH)
    if odd:
        reverse = orient(m, x, -target)
        zero = np.zeros(WIDTH)
        bias = .5 * (paired(zero, *data)[1] + paired(zero, *reverse)[1])

    def loss(beta):
        value, grad = paired(beta, *data)
        return value - bias @ beta, grad - bias

    return loss


def fit_reversal(m, x, target, keep, odd, shuffle):
    labels = target[keep]
    if shuffle:
        altered = np.random.default_rng(SEED).permutation(labels)
        check(not np.array_equal(labels, altered), 'No permutation')
        labels = altered
    return optimum(centered(m[keep], x[keep], labels, odd))


def learn(rows, mix, probes, bank):
    groups = [(x[:, :, :WIDTH], s, mask, mask) for x, s, mask in features(rows, mix, bank)]
    x, batch, norm, temp, total = pack(groups)
    scale = temp / norm
    m, contrasts_b, temp_b = contrasts(probes, bank, scale)
    primal = optimum(lambda z: objective(z, x, batch, 'set', total))
    mask = reachable(probes)
    full = np.ones_like(mask)
    levels = [('joint', mask, True), ('duals', mask, False), ('average', full, True),
              ('shuffle', mask, True), ('bands', full, False)]
    params = np.empty((WIDTH, len(levels)))
    fits = dict(ordinary=primal[3])
    for i, (name, keep, odd) in enumerate(levels):
        second = fit_reversal(m, contrasts_b, probes['target'], keep, odd, name == 'shuffle')
        beta, stats = ray(primal, second)
        fits[name] = stats
        fits[name + '_loss'] = second[3]
        params[:, i] = scale * beta
    info = dict(fits=fits, usable=total, active=int(mask.sum()), norm=float(norm),
                temp=float(temp), paired_temp=float(temp_b))
    original = dict(info, fits=dict(joint=fits['joint'], bands=primal[3], duals=fits['bands_loss']))
    info['action'] = audit(rows, mix, probes, bank, params, original)
    return params, info
