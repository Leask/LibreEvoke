"""Bounded continuous labels for A2-silent atom sign corrections."""

import numpy as np

from l1_encode import check
from l117_steps import FOLDS, validate
from l119_residual import VIEWS, fit, view
from l119_support import targets

NAMES = ('legacy', 'hard', 'continuous', 'bridge', 'slope', 'scramble',
         'dual_hard', 'dual_bridge')
SOURCES = ('hard', 'continuous', 'bridge', 'dual_hard', 'dual_bridge')
BUDGET = .05


def cdf(z):
    z = np.clip(z, -1., 1.)
    return .5 + z * (1. - .5 * np.abs(z))


def labels(gap, shift, scale):
    """Never soften an observed strict sign difference."""
    check((np.abs(shift) <= scale + 1.e-10).all(), 'Outside transported span')
    minus, plus = gap - shift, gap + shift
    hard = (minus > 0.).astype(float) - (plus > 0.)
    quiet = (hard == 0.) & (scale > 0.)
    den = np.where(quiet, scale, 1.)
    soft = np.where(quiet, cdf(minus / den) - cdf(plus / den), 0.)
    slope = np.where(quiet, -shift / den, 0.)
    return hard, soft, slope


def pooled(size, row, values):
    return np.stack([np.bincount(row, weights=w, minlength=size)
                     for w in (values, np.abs(values))], axis=1)


def evidence(data, ix, move):
    up, down, m = move
    row = data['row'][ix]
    slope = data['x'][ix, up[row]] - data['x'][ix, down[row]]
    result = labels(data['gap'][ix], m[row] * slope, m[row] * data['span'][ix])
    return [pooled(len(m), row, v) for v in result]


def dual_evidence(f, ix, move, active):
    """A unilateral gain matters only if the other side is correct."""
    up, down, m = move
    side = (2 * ix[:, None] + [0, 1]).ravel()
    row = f['row'][side]
    q = f['q'][row]
    x = f['x'][side] / q
    i = np.arange(len(row))
    gap = np.einsum('ij,ij->i', x, q) + f['alpha'] * f['lex'][ix].ravel()
    shift = m[row] * (x[i, up[row]] - x[i, down[row]])
    old = gap + np.where(active[row], shift, 0.) > 0.
    partner = old.reshape(-1, 2)[:, ::-1].ravel()
    h, c, _ = labels(gap, shift, m[row] * np.ptp(x, axis=1))
    eligible = partner & active[row]
    return [pooled(len(m), row, v * eligible) for v in (h, c)]


def flatten(soft, slope):
    """Remove boundary distance information within each query, not sign."""
    ratio = np.divide(slope[:, 0], slope[:, 1], out=np.zeros(len(slope)),
                      where=slope[:, 1] > 0.)
    return np.column_stack([ratio * soft[:, 1], soft[:, 1]])


def features(soft):
    value, mass = soft.T
    return np.column_stack([value / (1. + mass), np.log1p(mass),
                            np.abs(value) / (1. + mass)])


def example(f, data, parts, dual_ix):
    a, b, t = parts
    v = view(data, f['q'], parts)
    move = v['up'], v['down'], v['mass']
    left, right = (evidence(data, ix, move)[1] for ix in (a, b))
    hard, soft, slope = evidence(data, t, move)
    dh, dc = dual_evidence(f, dual_ix, move, v['active'])
    check(np.array_equal(v['valid'], v['active'] & (hard[:, 1] > 0)), 'Hard drift')
    x = np.column_stack([v['x'], features(left), features(right)])
    y = np.stack([hard, soft, flatten(soft, slope), dh, dc])
    return v, x, y * v['active'][None, :, None], right


def effective(signed, weight, linked):
    """Concentration after sign cancellation. No claim of independence."""
    group = np.bincount(linked, weights=signed)
    mass = np.abs(group).sum()
    sq = group @ group
    return [np.count_nonzero(weight), weight.sum(), mass,
            mass ** 2 / sq if sq > 0 else 0.,
            mass / weight.sum() if weight.sum() > 0 else 0.]


def normalize(y):
    numerator, mass = y.transpose(2, 0, 1)
    label = np.divide(numerator, mass, out=np.zeros_like(mass), where=mass > 0.)
    weight = mass / np.maximum(1., mass.sum(0))
    return label, weight


def choose(score, allowed, blocks):
    """Stable ordering within block; do not force negative overrides."""
    chosen = np.zeros(len(score), bool)
    for k in range(FOLDS):
        ix = np.flatnonzero(allowed & (blocks == k))
        order = ix[np.argsort(-score[ix], kind='stable')]
        take = order[:int(np.floor(BUDGET * len(ix)))]
        chosen[take] = score[take] > 0.
    return chosen


def learn(views, block, linked, rng):
    x = np.stack([v[1] for v in views])
    hard, soft, flat, dh, dc = np.stack([v[2] for v in views], axis=1)
    control = rng.choice([-1., 1.], size=int(linked.max()) + 1)
    perm = soft.copy()
    perm[:, :, 0] *= control[linked]
    targets_by_arm = (hard, hard, soft, hard + soft, hard + flat, hard + perm, dh, dh + dc)
    base = views[0][0]
    quiet = base['active'] & (base['observed'] == 0)
    stats = np.zeros((len(SOURCES), FOLDS, 5))
    scores = np.zeros((len(NAMES), len(block)))
    for j, (name, source) in enumerate(zip(NAMES, targets_by_arm)):
        label, weight = normalize(source)
        width = base['x'].shape[1] if name == 'legacy' else x.shape[2]
        for k in range(FOLDS):
            train = (block != k) & (weight > 0.)
            test = quiet & (block == k)
            totals = (weight * train).sum(0)
            if name in SOURCES:
                signed = (label * weight * train).sum(0)
                stats[SOURCES.index(name), k] = effective(signed, totals, linked)
            if np.count_nonzero(totals) < 10 or not test.any():
                continue
            scores[j, test] = fit(x[train][:, :width], label[train], weight[train],
                                  x[0, test, :width])
    check(np.isfinite(scores).all(), 'Invalid model output')
    return scores, stats


def select(f, db, data, split, held, seed):
    split = tuple(split)
    edges = [targets(db, ix, held) for ix in split]
    views = [example(f, data, (split[a], split[b], split[t]), edges[t]) for a, b, t in VIEWS]
    linked = f['links'][f['group']]
    block = f['block']
    scores, stats = learn(views, block, linked, np.random.default_rng(seed))
    base, _, _, right = views[0]
    out = {k: base[k] for k in ('active', 'observed', 'up', 'down', 'mass')}
    for a, b in [('up', 'down'), ('down', 'up')]:
        validate(f['q'], data['cap'], data['grid'], (base[a], base[b], base['mass']))
    quiet = base['active'] & (base['observed'] == 0)
    local = right[:, 0] / (1. + right[:, 1])
    actions = np.stack([choose(s, quiet, block) for s in [*scores, local]])
    return dict(**out, quiet=quiet, actions=actions, scores=scores, stats=stats, right=right)
