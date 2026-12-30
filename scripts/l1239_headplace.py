"""Predict marginal opening utility from one frozen Q64 at a time."""

import numpy as np
from scipy.stats import rankdata

from l1_encode import check
from l1216_companions import transfer
from l1238_opensignal import DRAWS, geometry, normalize

SEED = 123901
ARMS = ('strength', 'static', 'geometry', 'scrambled', 'displaced', 'heaviest')
FIELDS = ('raw', 'adjusted', 'mistakes', 'fix', 'risk')
CONTROLS = dict(geometry=('static', 'scrambled', 'displaced'),
                static=('strength', 'heaviest'))
COLUMNS = dict(strength=range(3), static=range(7), geometry=range(12),
               scrambled=(*range(7), *range(12, 17)), displaced=range(12))


def relations(vectors, w):
    gram = vectors @ vectors.T
    novelty = 1. / np.diag(np.linalg.inv(np.eye(len(w)) + gram))
    np.fill_diagonal(gram, 0.)
    mean = gram.sum(1) / (len(w) - 1)
    rms = np.sqrt((gram ** 2).sum(1) / (len(w) - 1))
    weighted = gram @ w / (w.sum() - w)
    np.fill_diagonal(gram, -np.inf)
    return mean, gram.max(1), weighted, rms, novelty


def features(head, ids, weights):
    unit, norm, bias, scale, permutation = head
    rows, masks = [], []
    for atoms, w in zip(ids, weights, strict=True):
        step = transfer(atoms, w, w)[0]
        cap, fits = geometry(w, step)
        eligible = fits > 0
        count = int(eligible.sum())
        check(count > 0 and (scale[atoms] > 0.).all(), 'Missing choices or inactive head')
        columns = [w, cap, fits, norm[atoms], bias[atoms], scale[atoms], w / scale[atoms]]
        for keys in (atoms, permutation[atoms]):
            columns.extend(relations(unit[keys], w))
        x = np.stack(columns, axis=1)
        check(np.isfinite(x).all(), 'Invalid features')
        x[eligible] = (rankdata(x[eligible], axis=0) - .5) / count - .5
        x[~eligible] = 0.
        rows.append(x)
        masks.append(fits)
    return np.stack(rows), np.stack(masks)


def fit(features, bins, ids, private):
    legal = bins > 0
    count = legal.sum(1, keepdims=True)
    target = normalize(private)[0].mean(1)
    target = (target - (target * legal).sum(1, keepdims=True) / count) * legal
    placebo = np.zeros_like(target)
    for i, mask in enumerate(legal):
        order = np.flatnonzero(mask)
        order = order[np.argsort(ids[i, order])]
        placebo[i, order] = np.roll(target[i, order], len(order) // 2)
    params = {}
    for key, columns in COLUMNS.items():
        y = placebo if key == 'displaced' else target
        x = features[:, :, columns]
        lhs = np.einsum('ijk,ijl->kl', x, x / count[:, :, None]) + np.eye(len(columns))
        rhs = np.einsum('ijk,ij->k', x, y / count)
        beta = np.linalg.solve(lhs, rhs)
        check(np.max(abs(lhs @ beta - rhs)) < 1.e-10, 'Coefficient residual')
        params[key] = beta
    return params


def select(params, features, bins, ids, w):
    values = {k: np.einsum('ijk,k->ij', features[:, :, COLUMNS[k]], b)
              for k, b in params.items()}
    values['heaviest'] = w
    selected = []
    for k in ARMS:
        priority = np.rint(values[k] * 2 ** 32)
        valid = np.where(bins > 0, priority, -np.inf)
        pick = np.lexsort((ids, -valid), axis=1)[:, 0]
        selected.append(pick)
    return np.stack(selected, axis=1)


def metrics(picks, bins, base, local, gains):
    peak = gains.max(1)
    unit = peak / np.maximum(peak.max(1, keepdims=True), np.finfo(float).tiny)
    errors = base < 0.
    risk = (base > 0.) & (base - local > 0.)
    fix = errors & (base + local <= 0.)
    rows = np.arange(len(picks))
    result, scores = {}, []
    for k, idx in zip(ARMS, picks.T, strict=True):
        group = bins == bins[rows, idx, None]
        check((bins[rows, idx] > 0).all(), 'Illegal opening')
        selected = unit[rows, idx]
        control = (unit * group).sum(1) / group.sum(1)
        diff = selected - control
        margin = local + peak[rows, idx]
        result[k] = dict(raw=float(selected.mean()), adjusted=float(diff.mean()),
                         mistakes=float(diff[errors].mean()) if errors.any() else 0.,
                         fix=int((fix & (base + margin > 0.)).sum()),
                         risk=int((risk & (base - margin <= 0.)).sum()))
        scores.append(diff)
    return result, np.stack(scores, axis=1)


def gates(result, adjusted):
    values = adjusted.reshape(-1, 2, len(ARMS)).mean(1)
    samples = np.random.default_rng(SEED).choice(values, size=(DRAWS, len(values)), axis=0)
    means = dict(zip(ARMS, samples.mean(1).T, strict=True))
    lower, passed = {}, {}
    for key, refs in CONTROLS.items():
        lower[key] = {}
        for other in ('zero', *refs):
            diff = means[key] - means.get(other, 0.)
            lower[key][other] = float(np.quantile(diff, .05, method='lower'))
        raw = all(result[key]['raw'] > result[k]['raw'] for k in refs)
        passed[key] = raw and result[key]['mistakes'] > 0. and min(lower[key].values()) > 0.
    return passed, lower
