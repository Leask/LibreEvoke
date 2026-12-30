"""Weak ordinal direction transfer from fully observed rectangles."""

import numpy as np

from l1_encode import check
from l1189_funnel import balanced
from l1190_polarityfit import catalog, features, layout, unit

DRAWS = 63
SEED = 119201
FIELDS = ('rows', 'source_links', 'usable_s', 'usable_t', 'diff', 'strict',
          'plus', 'neg_tie', 'constant', 'placebo', 'worst', 'delta', 'worst_strict')


def gradients(keys, q, doc, packed, state, weight, peak):
    """Derivative of each key under a centered-token log-impact update."""
    query, items = keys[packed.ravel()].T
    ordered = doc[items]
    size = np.diff(ordered.indptr)
    row = np.repeat(np.arange(len(items)), size)
    pos = np.arange(ordered.nnz) + np.repeat(doc.indptr[items] - ordered.indptr[:-1], size)
    hit = np.asarray(q[query[row], ordered.indices]).ravel().astype(float)
    use = peak[pos] & (hit != 0.)
    out = np.zeros((len(items), state[-1].shape[1]))
    if use.any():
        x = features(doc, state, weight, items[row[use]], pos[use])['contrast']
        impact = hit[use] * ordered.data[use]
        np.add.at(out, row[use], x * impact[:, None])
    delta = out[::2] - out[1::2]
    return unit(delta[::2]), unit(delta[1::2])


def votes(x, target, features, source):
    groups, index, size = np.unique(source, return_inverse=True, return_counts=True)
    means = np.zeros((len(groups), features.shape[1]))
    np.add.at(means, index, features / size[index, None])
    out = x @ means.T
    out[target[:, None] == groups] = 0.
    return out


def minimum_gain(sign, new, ref, g, w):
    check(g.max() >= 1, 'Single group')
    d = .5 * sign * (np.sign(new) - np.sign(ref))
    gap = np.bincount(g, w * d)
    return float((gap.sum() - gap.max()) / (len(gap) - 1))


def study(keys, links, q, doc, take, groups, state, rebuilt, ref, packed, fold):
    check(not take[packed].any(), 'Held source')
    rows, pos, sign = catalog(keys, q, take, groups, rebuilt, ref)
    mapping = np.full(doc.shape[0], -1, int)
    mapping[keys[~take, 1]] = links[~take]
    check(np.array_equal(mapping[keys[~take, 1]], links[~take]), 'Group ambiguity')
    check((mapping[rows] >= 0).all(), 'Missing links')
    weight = rebuilt[-1]
    x = features(doc, state, weight, rows, pos)['contrast']
    s, t = gradients(keys, q, doc, packed, state, weight, rebuilt[2])
    source = links[packed[:, 0]]
    check((links[packed] == source[:, None]).all(), 'Split source')
    a, b = [votes(x, mapping[rows], z, source) for z in (s, t)]
    u, v = a.sum(1), b.sum(1)
    g, w = layout(rows, mapping)
    rng = np.random.default_rng(SEED + fold)
    shuffled = u[:, None] - b @ rng.choice([-1., 1.], size=(b.shape[1], DRAWS))
    null = (.5 + .5 * np.sign(shuffled * sign[:, None])).T @ w / ref['links']
    stats = {k: balanced(rows, mapping, sign, value) for k, value in
             [('strict', u), ('diff', u - v), ('plus', u + v), ('neg_tie', -v)]}
    main = stats['diff']
    check(main['links'] == ref['links'] and abs(main['up'] - ref['up']) < 1.e-12, 'Target drift')
    r = dict(rows=len(packed), source_links=a.shape[1], usable_s=int(s.any(1).sum()),
             usable_t=int(t.any(1).sum()), constant=max(main['up'], 1. - main['up']),
             placebo=float(np.quantile(null, .95, method='higher')), worst=main['worst'],
             delta=main['rate'] - stats['strict']['rate'],
             worst_strict=minimum_gain(sign, u - v, u, g, w))
    r.update({k: d['rate'] for k, d in stats.items()})
    best = max(r[k] for k in ('constant', 'strict', 'plus', 'neg_tie', 'placebo'))
    r['passed'] = min(main['rate'] - best, r['worst'], r['worst_strict']) > 1.e-12
    return r, null
