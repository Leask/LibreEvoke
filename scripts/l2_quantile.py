"""Grade-constrained order statistics and paired FIT readout."""

import numpy as np

from l2_metrics import delta, evaluate
from l2_order import project

ARMS = ('Quant', 'Pool', 'Shuffle', 'Means')
PERMUTATION = 21401


def unit(x):
    z = x.astype(float) - float(x[0])
    z -= z.mean()
    norm = np.linalg.norm(z)
    return z / norm if norm else z


def rearrange(raw, grade):
    if (raw.ndim != 1 or raw.shape != grade.shape or not np.isfinite(raw).all()
            or not np.isin(grade, np.arange(4)).all() or len(np.unique(grade)) < 2):
        raise ValueError('Strict aligned slate required')
    order = np.lexsort((raw, grade))
    pos = np.sort(raw.astype(float))
    t, y = raw[order], grade[order]
    cuts = np.flatnonzero((t[1:] != t[:-1]) | (y[1:] != y[:-1])) + 1
    affected = 0
    for start, end in zip([0, *cuts], [*cuts, len(pos)], strict=True):
        group = pos[start:end]
        if group[0] != group[-1]:
            affected += len(group)
            group[:] = group.mean()
    z = np.empty_like(pos)
    z[order] = pos
    if not np.isclose(z.sum(), raw.sum(dtype=float), rtol=1.e-12, atol=1.e-10):
        raise ValueError('Broken conservation')
    return z, affected


def schedule(raw, grades):
    rng = np.random.default_rng(PERMUTATION)
    arms = {k: [] for k in ARMS}
    stats = []
    for t, y in zip(raw, grades, strict=True):
        q, affected = rearrange(t, y)
        pool = project(t, y)
        null, means = q.copy(), q.copy()
        for level in np.unique(y):
            mask = y == level
            null[mask] = rng.permutation(q[mask])
            means[mask] = q[mask].mean()
        i, j = np.where(y[:, None] > y)
        for key, z in zip(ARMS, (q, pool, null, means), strict=True):
            if np.any(z[i] < z[j] - 1.e-10):
                raise ValueError('Human inversion')
            arms[key].append(z)
        stats.append([len(i), (t[i] < t[j]).sum(), (pool[i] == pool[j]).sum(),
                      (q[i] == q[j]).sum(), affected, np.linalg.norm(unit(q) - unit(pool)) > 1.e-8,
                      not np.array_equal(null, q)])
    fields = ('pairs', 'reversals', 'pool_ties', 'quant_ties', 'averaged', 'directions', 'shuffled')
    return arms, dict(zip(fields, np.sum(stats, axis=0).astype(int).tolist(), strict=True))


def support(counts):
    if ([counts[k] for k in ('pairs', 'reversals', 'pool_ties')] != [19861, 5542, 2779]
            or counts['quant_ties'] * 2 > counts['pool_ties']
            or min(counts['directions'], counts['shuffled']) < 64):
        raise ValueError('Missing support or changed teacher')


def decide(gaps, flat):
    checks = dict(ndcg=gaps['zero']['ndcg']['mean'] >= .001,
                  strict=gaps['zero']['strict']['mean'] >= .002,
                  pool=all(gaps['Pool'][k]['mean'] > 0 for k in ('ndcg', 'strict')),
                  identity=all(gaps['Shuffle'][k]['mean'] + gaps['Means'][k]['mean'] >= 0
                               for k in ('ndcg', 'strict')),
                  direction=gaps['zero']['cosine']['mean'] > 0 and flat == 0)
    return dict(advance=all(checks.values()), checks=checks)


def assess(predictions, targets, y, sizes, flat):
    cuts = sizes.cumsum()[:-1]
    labels = np.split(y, cuts)
    ref = np.split(predictions['zero'], cuts)
    arrays, stats = {}, {}
    for k, pred in predictions.items():
        ndcg, strict = evaluate(pred, y, sizes).T
        rows = []
        for z, base, t, g in zip(np.split(pred, cuts), ref, targets, labels, strict=True):
            i, j = np.where(g[:, None] > g)
            d = .5 * (np.sign(z[i] - z[j]) - np.sign(base[i] - base[j])).astype(float)
            rows.append([unit(z) @ unit(t), np.maximum(d, 0).mean(), np.maximum(-d, 0).mean()])
        cosine, fixed, broken = np.array(rows).T
        arrays[k] = dict(ndcg=ndcg, strict=strict, cosine=cosine, fixed=fixed, broken=broken)
        stats[k] = {name: float(v.mean()) for name, v in arrays[k].items()}
    for v in arrays.values():
        if not np.allclose(v['strict'] - arrays['zero']['strict'], v['fixed'] - v['broken'],
                           rtol=0., atol=1.e-12):
            raise ValueError('Unbalanced strict changes')
    gaps = {k: {m: delta(arrays['Quant'][m], a[m]) for m in ('ndcg', 'strict', 'cosine')}
            for k, a in arrays.items() if k != 'Quant'}
    return dict(**decide(gaps, flat), stats=stats, gaps=gaps)
