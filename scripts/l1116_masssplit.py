"""Frozen document interventions; compare the same sparse support."""

import numpy as np

from l1_encode import check

NAMES = ('grid', 'slack')
ARMS = ('lexical', 'global', 'scalar') + tuple(
    name + suffix for name in NAMES for suffix in ('', '_fixed', '_unit', '_ratio')
)


def average(row, mass, values):
    total = np.bincount(row, weights=mass)
    check((total > 0.).all(), 'Empty document')
    return np.bincount(row, weights=mass * values) / total


def project(row, mass, m, target):
    """Minimize sum d_i (y_i-m_i)^2 at a prescribed weighted mean."""
    check(.5 <= target <= 1.5 and (mass > 0.).all(), 'Invalid projection')
    check(m.min() >= .5 - 1.e-12 and m.max() <= 1.5 + 1.e-12, 'Input range')
    total = np.bincount(row, weights=mass)
    y = m.copy()
    # From a feasible box point each row moves in one direction only.
    # Once clipped, that coordinate cannot re-enter the active set.
    live = np.ones(len(row), dtype=bool)
    for _ in range(1 + int(np.bincount(row).max())):
        gap = total * target - np.bincount(row, mass * y)
        if (abs(gap) <= 1.e-11 * total).all():
            return y
        size = np.bincount(row, mass * live)
        delta = np.divide(gap, size, out=np.zeros_like(gap), where=size > 0.)
        y += delta[row] * live
        live &= (y > .5) & (y < 1.5)
        np.clip(y, .5, 1.5, out=y)
    raise ValueError('Projection residual')


def context(row, mass, band, coef, pos, response):
    # L1.70, stopping before the single FP16 rounding.
    c = coef[band]
    cell = row * 9 + band
    radius = np.minimum(c - .5, 1.5 - c) * (pos >= 0)
    x = response[pos].astype(float)
    w = mass * radius
    count = np.bincount(cell, w)
    mean = np.divide(np.bincount(cell, w * x), count, out=np.zeros_like(count), where=count > 0.)
    delta = .5 * radius * (x - mean[cell])
    check(abs(np.bincount(cell, mass * delta)).max() < 1.e-10, 'Cell')
    return c, c + delta


def variants(row, mass, grid, slack, scale):
    scalar = average(row, mass, grid)
    check(abs(scalar - average(row, mass, slack)).max() < 1.e-10, 'Grid mass')
    yield 'global', np.full_like(mass, scale), scale
    yield 'scalar', scalar[row], scalar
    for key, m in zip(NAMES, (grid, slack), strict=True):
        yield key, m, scalar
        yield key + '_fixed', project(row, mass, m, scale), scale
        yield key + '_unit', project(row, mass, m, 1.), 1.
        ratio = m / scalar[row]
        check(abs(ratio * scalar[row] - m).max() < 1.e-12, 'Factorization')
        yield key + '_ratio', ratio, 1.


def rebuild(d, band, coef, pos, response, train):
    check(np.diff(d.indptr).min() > 0 and (d.data > 0.).all(), 'Base support')
    ids = np.unique(train)
    train_doc = d[ids]
    cells = np.repeat(np.isin(np.arange(d.shape[0]), ids), np.diff(d.indptr))
    counts = np.bincount(band[cells], train_doc.data, minlength=9)
    scale = float(counts @ coef / counts.sum())
    check(.5 <= scale <= 1.5, 'Global scale')
    stats = {k: dict(bounds=0, fp=0., exact=0., slots=0, moved=0) for k in ARMS[1:]}
    outputs = {k: np.empty_like(d.data) for k in stats}
    scalars = []
    for start in range(0, d.shape[0], 1024):
        stop = min(start + 1024, d.shape[0])
        sl = slice(d.indptr[start], d.indptr[stop])
        row = np.repeat(np.arange(stop - start), np.diff(d.indptr[start:stop + 1]))
        mass = d.data[sl].astype(float)
        g, s = context(row, mass, band[sl], coef, pos[sl], response)
        scalars.extend(average(row, mass, g))
        for k, value, target in variants(row, mass, g, s, scale):
            out = outputs[k][sl]
            out[:] = (mass * value).astype('e')
            check(np.isfinite(out).all() and out.min() > 0., 'Posting')
            record = stats[k]
            record['slots'] += len(out)
            record['moved'] += int(np.count_nonzero(out != mass))
            record['bounds'] += int(np.count_nonzero((value < .5 - 1.e-9) | (value > 1.5 + 1.e-9)))
            for key, v in [('exact', value), ('fp', out.astype(float) / mass)]:
                err = np.abs(average(row, mass, v) / target - 1.).max()
                record[key] = max(record[key], float(err))
    for k, r in stats.items():
        check(r['slots'] == d.nnz and (not r['bounds'] or k.endswith('_ratio')), 'Escaped bound')
        check(r['fp'] < .001 and r['exact'] < 1.e-9, 'Mass')
    return outputs, dict(arms=stats, scale=scale, quantile=np.quantile(scalars, [0., .5, 1.]).tolist())


def report(rows, group, links, scores):
    _, ix = np.unique(group, return_inverse=True)
    groups, counts = np.unique(group, return_counts=True)
    _, cluster = np.unique(links[groups], return_inverse=True)
    sizes = np.bincount(cluster)
    arms = {}
    for name, value in scores.items():
        delta = value[rows[:, ::2]] - value[rows[:, 1::2]]
        check(np.isfinite(delta).all(), 'Score')
        win = (delta > 0.).all(1)
        net = win.astype(int) - (delta < 0.).all(1)
        result = []
        for y in (win, net):
            comp = np.bincount(ix, y) / counts
            link = np.bincount(cluster, comp) / sizes
            result.append([int(y.sum()), float(comp.mean()), float(link.mean())])
        arms[name] = result
    return dict(n=len(rows), groups=len(counts), links=len(sizes), arms=arms)


def evaluate(db, paired, scores, mask):
    tables = {}
    for name, ix in [('dual', db['dual']), ('ordinary', db['ordinary']), ('agree', paired['agree'][0])]:
        rows = ix[mask[ix[:, 0]]]
        check(mask[rows].all(), 'Mixed folds')
        tables[name] = report(rows, db['group'][rows[:, 0]], db['links'], scores)
    return tables


def screen(tables, outside):
    a = tables['agree']['arms']
    base, scalar, glob = (np.array(a[k][0][1:]) for k in ('lexical', 'scalar', 'global'))
    why = {}
    for key in NAMES:
        fixed = np.array(a[key + '_fixed'][0][1:])
        why[key] = bool((fixed >= base).all() and (scalar < glob).all()
                        and a[key + '_unit'][0][1] > a[key][0][1])
    gates = {}
    for name in NAMES:
        for k in (name + '_unit', name + '_fixed'):
            d = tables['dual']['arms']
            rank = all((np.array(d[k]) > np.array(d[j]) + 1.e-12).all()
                       for j in ('lexical', 'scalar', 'global'))
            out = outside['dual']['arms']
            other = all(out[k][i][0] > out['lexical'][i][0] for i in (0, 1))
            retain = {}
            for t in ('ordinary', 'agree'):
                arms = tables[t]['arms']
                retain[t] = bool((np.array(arms[k][0]) + 1.e-12 >= arms['lexical'][0]).all())
            gates[k] = dict(rank=rank, outside=other, **retain)
    return dict(mass=why, candidates=gates)
