"""Source-only correction diagnostics at matched incumbent ranks."""

import numpy as np

from l1_encode import check

NAMES = ('raw', 'relative', 'direction', 'gap', 'joint')


def centering(key, x):
    _, ix, count = np.unique(key, return_inverse=True, return_counts=True)
    totals = np.zeros((len(count), x.shape[1]))
    np.add.at(totals, ix, x)
    return x - totals[ix] / count[ix, None]


def gap_columns(s, pairs, key, y):
    centered = s.reshape(-1, 8) - s.reshape(-1, 8).mean(1, keepdims=True)
    width = np.sqrt(np.mean(centered ** 2, axis=1))
    rank = np.argsort(np.argsort(-s.reshape(-1, 8), kind='stable'), axis=1).ravel()
    a, b = pairs.T
    check(np.array_equal(np.minimum(rank[a], rank[b]) * 8 + np.maximum(rank[a], rank[b]), key),
          'Rank identity')
    m = (s[a] - s[b]) * y
    check((m > 0).all() and (width > 0).all(), 'Unexpected tie or orientation')
    return np.column_stack((m, m / width[a // 8]))


def learn(key, y, g, x):
    n = len(y)
    features = np.column_stack([g, x])
    check(np.isfinite(features).all() and np.all(abs(y) == 1), 'Training sample')
    a = centering(key, features)
    b = centering(key, y[:, None]).ravel()
    gaps, cells = a[:, :2], a[:, 2:]

    def solve(v, out):
        coef, _, rank, _ = np.linalg.lstsq(v, out, rcond=1.e-10)
        check(rank == v.shape[1], 'Insufficient rank')
        return coef

    base = solve(gaps, b)
    full = solve(a, b)
    rx = cells - gaps @ solve(gaps, cells)
    ry = b - gaps @ base
    check(np.allclose(full[2:], solve(rx, ry), atol=1.e-9, rtol=1.e-8), 'Partial regression')
    check(np.max(abs(gaps.T @ rx)) / n < 1.e-10, 'Nuisance drift')
    return dict(direction=cells.T @ b / n, residual=rx.T @ ry / n, gap=base, joint=full)


def predict(model, g, x):
    scores = np.column_stack([g, x @ model['direction'], g @ model['gap'],
                              np.column_stack([g, x]) @ model['joint']])
    check(np.isfinite(scores).all(), 'Prediction')
    return scores


def compare(key, y, scores):
    n = len(y) // 2
    check(len(y) == 2 * n and np.all(key[::2] != key[1::2]), 'Cluster')
    check(scores.shape == (2 * n, len(NAMES)), 'Predictions')
    losses = np.flatnonzero(y < 0.)
    good = np.flatnonzero(y > 0.)
    same = key[losses, None] == key[good]
    check(not np.any(same & (losses[:, None] // 2 == good // 2)), 'Self control')
    delta = scores[good][None] - scores[losses][:, None]
    value = ((delta > 0.) + .5 * (delta == 0.)) * same[:, :, None]

    def estimate(skip):
        cols = (good // 2 != skip).astype(float)
        denom = same @ cols
        ok = (denom > 0) & (losses // 2 != skip)
        q = losses[ok] // 2
        count = np.bincount(q, minlength=n)
        total = np.count_nonzero(count)
        check(total > 0, 'No matched errors')
        weight = np.zeros(len(losses))
        weight[ok] = 1. / (count[q] * denom[ok] * total)
        score = np.einsum('ijk,i,j->k', value, weight, cols, optimize=True)
        return score, int(total), int(ok.sum())

    main, questions, used = estimate(-1)
    dropped = np.array([estimate(i)[0] for i in range(n)])
    worst = float(np.min(dropped[:, -1] - dropped[:, -2]))
    return dict(auc=dict(zip(NAMES, main.tolist())), errors=len(losses),
                matched=used, questions=questions, controls=int(same.sum()), worst=worst,
                passed=bool(worst > 1.e-12 and main[-1] > max(main[0], main[1], main[-2]) + 1.e-12))


def two_way(banks, parent):
    learned = {k: learn(*banks[k]) for k in 'ab'}
    raw = float(learned['a']['direction'] @ learned['b']['direction'])
    check(abs(raw - parent) < 1.e-10, 'L1.141 reproduction')
    cross = float(learned['a']['residual'] @ learned['b']['residual'])
    result = {}
    for source, target in [('a', 'b'), ('b', 'a')]:
        key, y, g, x = banks[target]
        p = predict(learned[source], g, x)
        result[source + '_to_' + target] = compare(key, y, p)
    return dict(raw=raw, adjusted=cross, transfer=result,
                passed=cross > 0. and all(v['passed'] for v in result.values()))
