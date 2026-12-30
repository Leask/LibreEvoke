"""Fixed replay and within-cell discrimination, with no refit."""

import numpy as np

from l1_encode import check
from l189_exclusive import weights
from l190_dependence import predict
from l191_odds import ARMS, inputs


def replay(xs, prior, heads):
    result = {}
    for key in ARMS:
        use = key if key in ('shuffle', 'column', 'shared') else 'learned'
        x, z = xs[0][use], xs[1][use]
        if key == 'product':
            result[key] = predict(x, prior[0]) * predict(z, prior[1])
        else:
            result[key] = predict(inputs(x, z, key, prior), heads[key])
    return result


def preference(cell, p, share):
    """Other-draw mass below minus above, excluding ties."""
    ix = np.lexsort((p, cell))
    r, v, w = cell[ix], p[ix], share[ix]
    steps = np.r_[0, 1 + np.flatnonzero((r[1:] != r[:-1]) | (v[1:] != v[:-1]))]
    tied = np.add.reduceat(w, steps)
    rows = r[steps]
    starts = np.r_[0, 1 + np.flatnonzero(rows[1:] != rows[:-1])]
    # Reset cumulative weights at each cell, including singletons.
    cdf = np.cumsum(tied)
    before = np.r_[0., cdf[:-1]]
    lower = before - np.repeat(before[starts], np.diff(np.r_[starts, len(steps)]))
    out = np.empty(len(ix), dtype=float)
    out[ix] = np.repeat(2. * lower + tied - 1., np.diff(np.r_[steps, len(ix)]))
    return out


def decompose(row, group, mass, y, outputs):
    _, cell = np.unique(row, return_inverse=True)
    check(np.all(mass > 0.) and len(mass) > 0, 'Hit weights')
    total = np.bincount(cell, mass)
    share = mass / total[cell]

    def avg(v):
        return np.bincount(cell, share * v)[cell]

    check(np.array_equal(group, group[np.unique(cell, return_index=True)[1]][cell]),
          'Mixed component')
    wt = dict(pooled=mass / mass.sum(), component=weights(group, mass))
    center = avg(y)
    noise = y * (1. - y)
    bound = y * preference(cell, y, share)
    result = {}
    for arm, raw in outputs.items():
        p = np.clip(raw, 1.e-12, 1. - 1.e-12)
        h = avg(p)
        gain = y * preference(cell, p, share)
        err = (center - h) ** 2
        var = (p - h) ** 2
        cov = (y - center) * (p - h)
        residual = noise + (y - center - (p - h)) ** 2
        full = noise + (y - p) ** 2
        tab = np.c_[full, err, residual, var, cov, gain, bound]
        result[arm] = {}
        for name, w in wt.items():
            s = w @ tab
            check(abs(s[0] - s[1] - s[2]) < 1.e-10, 'Brier split')
            check(abs(s[5]) <= s[6] + 1.e-9, 'Selection bound')
            check(abs(s[2] - s[3] + 2. * s[4] - w @ (center * (1. - center))) < 1.e-9,
                  'Residual identity')
            result[arm][name] = s.tolist()
    return dict(cells=len(total), hits=len(y), arms=result)
