"""Equal-count exposure control and label-free ridge-direction coverage."""

import numpy as np

from l1_encode import check
from l157_project import PAIRS, local

DRAWS = ('draw0', 'draw1', 'draw2', 'draw3')


def sample(available, n, rng):
    ix = rng.choice(np.flatnonzero(available), n, replace=False)
    keep = np.zeros_like(available, dtype=bool)
    keep[ix] = True
    check(keep.sum() == n and available[keep].all(), 'Sample drift')
    return keep


def coverage(x, train, pairs):
    out = np.zeros(len(pairs))
    n = int(train.sum())
    if n < 3 or len(pairs) == 0:
        return out
    z = x[train] - x[train].mean(0)
    ridge = .05 * np.square(z).sum() / (n - 1)
    if ridge <= 1.e-14:
        return out
    v = x[pairs[:, 0]] - x[pairs[:, 1]]
    gram = z @ z.T
    gram.flat[::n + 1] += ridge
    cross = z @ v.T
    top = np.sum(cross * np.linalg.solve(gram, cross), axis=0)
    norm = np.square(v).sum(1)
    np.divide(top, norm, out=out, where=norm > 0.)
    check(out.min() >= -1.e-8 and out.max() <= 1. + 1.e-8, 'Coverage bounds')
    return out.clip(0., 1.)


def controls(q, x, base, teacher, bucket, seed, pairs, which):
    eligible = np.isfinite(teacher)
    rng = np.random.default_rng(seed)
    result = {k: np.full((len(base), len(PAIRS)), np.nan) for k in DRAWS}
    h = np.full(len(pairs), np.nan)
    exposure = np.zeros((len(pairs), len(DRAWS)), int)
    for k, (a, b) in enumerate(PAIRS):
        use = which == k
        if not use.any():
            continue
        fit = eligible & (bucket != a) & (bucket != b)
        check(not fit[pairs[use]].any(), 'Exposed product')
        h[use] = coverage(x, fit, pairs[use])
        for m, key in enumerate(DRAWS):
            keep = sample(eligible, int(fit.sum()), rng)
            exposure[use, m] = keep[pairs[use]].sum(1)
            result[key][:, k] = local(q, x, base, teacher, keep, rng)[0]
    check(np.isfinite(h).all(), 'Missing span')
    return result, h, exposure


def strata(m, h, groups):
    out = {}
    check(h.shape == m['learned'].shape, 'Support alignment')
    high = h >= .5
    s, t, z = (m[k] for k in ('lexical', 'teacher', 'learned'))
    for key, mask in [('high', high), ('low', ~high)]:
        usable = mask & (s < 0.) & (t > 0.)
        harmful = mask & (s > 0.) & (t < 0.)
        out[key] = dict(n=int(mask.sum()), missed=int(usable.sum()), bad=int(harmful.sum()),
                        recovered=int((usable & (z > 0.)).sum()), spoiled=int((harmful & (z < 0.)).sum()),
                        change=int((mask & (z > 0.)).sum() - (mask & (s > 0.)).sum()))
    for key, selected in [('both', high.all(1)), ('other', ~high.all(1))]:
        if not selected.any():
            continue
        _, inv, count = np.unique(groups[selected], return_inverse=True, return_counts=True)
        stats = {}
        for name, v in m.items():
            wins = (v[selected] > 0.).all(1)
            net = wins.astype(int) - (v[selected] < 0.).all(1)
            stats[name] = [int(wins.sum()), int(net.sum()),
                           float((np.bincount(inv, wins) / count).mean()),
                           float((np.bincount(inv, net) / count).mean())]
        out[key] = dict(n=int(selected.sum()), groups=len(count), scores=stats)
    return out
