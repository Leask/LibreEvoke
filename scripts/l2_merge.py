"""Fixed arithmetic contrasts on additive updates from the same origin."""

import numpy as np

from l2_metrics import delta

NAMES = ('A', 'B', 'Mean', 'Plus', 'Minus')


def factors(a, b):
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError('Layer shape')
    a, b = a.astype(float), b.astype(float)
    na, nb = map(np.linalg.norm, (a, b))
    m, d = .5 * (a + b), .5 * (a - b)
    nm, nd = map(np.linalg.norm, (m, d))
    if (not np.isfinite([na, nb, nm, nd]).all() or min(nm, nd) <= 0
            or not np.isclose(na, nb, rtol=1.e-6, atol=0.)):
        raise ValueError('Non-comparable scale')
    d *= nm / nd
    inner = float(np.sum(m * d) / nm ** 2)
    if abs(inner) > 1.e-5:
        raise ValueError('Non-orthogonal control')
    shared = a * b > 0
    info = dict(norm_a=float(na), norm_b=float(nb), mean_norm=float(nm), half_diff_norm=float(nd),
                cosine=float(np.sum(a * b) / (na * nb)), control_cosine=inner,
                agreement=float(shared.mean()), energy=float(np.sum(m[shared] ** 2) / nm ** 2))
    return dict(zip(NAMES, (v.astype(np.float32) for v in (a, b, m, d, -d)), strict=True)), info


def remainder(n, groups):
    ids = [i for group in groups.values() for i, _, _ in group]
    if len(set(ids)) != len(ids) or not ids or min(ids) < 0 or max(ids) >= n:
        raise ValueError('Overlapping or invalid cohorts')
    keep = np.ones(n, dtype=bool)
    keep[ids] = False
    return keep


def compare(rows, work):
    if set(rows) != {'zero', *NAMES}:
        raise ValueError('Missing contrast')
    effects = {}
    for i, key in enumerate(('coverage', 'ndcg', 'strict')):
        valid = np.isfinite(rows['zero'][i])
        if not valid.any() or any(not np.array_equal(valid, np.isfinite(v[i])) for v in rows.values()):
            raise ValueError('Support drift')
        values = {k: v[i][valid] for k, v in rows.items()}
        avg = (values['A'] + values['B']) / 2
        noise = (values['Plus'] + values['Minus']) / 2
        effects[key] = {k: delta(values['Mean'], b) for k, b in
                        dict(zero=values['zero'], parents=avg, contrast=noise).items()}
    x = effects['ndcg']
    checks = dict(gain=min(x['zero']['mean'], x['parents']['mean']) >= .001,
                  lower=x['zero']['ci'][0] > 0., contrast=x['contrast']['mean'] > 0,
                  retention=min(effects[k]['zero']['mean'] for k in ('coverage', 'strict')) >= -.002,
                  cost=work['Mean']['count'] <= 1.02 * work['zero']['count']
                  and all(work['Mean'][k] <= work['zero'][k] for k in ('mean', 'p95')))
    return dict(effects=effects, checks=checks, advance=all(checks.values()))
