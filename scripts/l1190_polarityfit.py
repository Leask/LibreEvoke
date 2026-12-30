"""Direct sign training on frozen, label-informed repair rosters."""

import numpy as np

from l1_encode import check
from l1169_slotbounds import capacity, guards, lookup
from l1170_slotpack import plans
from l1173_sloteffect import normalize
from l1181_tokenreach import slots
from l1189_funnel import balanced

DRAWS = 63
SEED = 119001
ARMS = ('item', 'contrast', 'scale')
FIELDS = ('items', 'mixed', 'slots', 'contradictory', 'actions', 'item', 'contrast', 'scale',
          'constant', 'external', 'placebo', 'advantage', 'worst')


def catalog(keys, q, take, groups, rebuilt, reference):
    doc, idle, peak, old = rebuilt[:4]
    view = lookup(q, doc, keys, take)
    cap = capacity(view, guards(groups, old))
    entries = plans(keys, groups['dual'], old, view, cap)['fixed']
    free = [e for e in entries if idle[e[0][0]]]
    actions = np.array([m[:3] for m, _, _ in free])
    pos = slots(doc, actions[:, 0], actions[:, 1])
    ok = peak[pos]
    check(len({e[2] for e, use in zip(free, ok) if use}) == reference['peak'], 'Roster')
    unique = np.unique(np.c_[actions[ok, 0], pos[ok], actions[ok, 2]], axis=0)
    check(len(unique) == reference['actions'], 'Distinct labels')
    return unique.T


def unit(x):
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > 1.e-12)


def features(doc, state, weight, rows, pos):
    token, owner, h = state
    ids, index = np.unique(rows, return_inverse=True)
    active = np.flatnonzero(np.isin(owner, ids))
    item = np.searchsorted(ids, owner[active])
    avg = np.zeros((len(ids), h.shape[1]))
    for start in range(0, len(active), 4096):
        loc = slice(start, start + 4096)
        k = active[loc]
        np.add.at(avg, item[loc], normalize(h[k]) * weight[k, None])
    check(np.allclose(np.bincount(item, weight[active]), 1.), 'Missing mass')
    check(np.array_equal(owner[token[pos]], rows), 'Wrong peak')
    contrast = normalize(h[token[pos]]) - avg[index]
    sub = doc[ids].astype(float)
    length = np.sqrt(np.asarray(sub.multiply(sub).sum(1)).ravel())
    return dict(item=unit(avg)[index], contrast=unit(contrast), scale=np.log(length[index, None]))


def layout(rows, group):
    ids, index, count = np.unique(rows, return_inverse=True, return_counts=True)
    _, g, n = np.unique(group[ids], return_inverse=True, return_counts=True)
    w = 1. / (count[index] * n[g[index]])
    check(np.allclose(np.bincount(g[index], w), 1.), 'Unbalanced links')
    return g[index], w


def predict(x, group, w, sign):
    # Per-class sufficient statistics, then remove the complete scored link.
    means = []
    usable = np.ones(int(group.max()) + 1, bool)
    for direction in (-1, 1):
        mass = w * (sign == direction)
        sums = np.zeros((len(usable), x.shape[1]))
        np.add.at(sums, group, mass[:, None] * x)
        count = np.bincount(group, mass)
        total = count.sum() - count
        usable &= total > 1.e-12
        means.append((sums.sum(0) - sums) / np.maximum(total[:, None], 1.e-12))
    neg, pos = means
    midpoint = .5 * (neg + pos)
    score = np.einsum('ij,ij->i', x - midpoint[group], (pos - neg)[group])
    return np.where(usable[group], score, 0.)


def conflicts(ids, sign):
    return len(np.intersect1d(ids[sign > 0], ids[sign < 0]))


def study(keys, links, q, take, groups, state, rebuilt, ref, fold):
    rows, pos, sign = catalog(keys, q, take, groups, rebuilt, ref)
    doc, weight = rebuilt[0], rebuilt[-1]
    mapping = np.full(doc.shape[0], -1, int)
    mapping[keys[~take, 1]] = links[~take]
    check(np.array_equal(mapping[keys[~take, 1]], links[~take]), 'Ambiguous link')
    check(not np.isin(rows, keys[take, 1]).any(), 'Held example')
    check(len(np.unique(rows)) == ref['items'], 'Item roster')
    data = features(doc, state, weight, rows, pos)
    g, w = layout(rows, mapping)
    check(g.max() + 1 == ref['links'], 'Group roster')
    details = {}
    for arm in ARMS:
        vote = predict(data[arm], g, w, sign)
        details[arm] = balanced(rows, mapping, sign, vote)
    result = details['item']
    check(np.isclose(result['up'], ref['up'], atol=1.e-12, rtol=0.), 'Label balance')
    rng = np.random.default_rng(SEED + fold)
    placebo = []
    for _ in range(DRAWS):
        y = sign * rng.choice([-1, 1], size=ref['links'])[g]
        vote = predict(data['item'], g, w, y)
        placebo.append(balanced(rows, mapping, y, vote)['rate'])
    p95 = float(np.quantile(placebo, .95, method='higher'))
    r = dict(items=ref['items'], mixed=conflicts(rows, sign), slots=len(np.unique(pos)),
             contradictory=conflicts(pos, sign), actions=len(sign), details=details,
             constant=max(result['up'], 1. - result['up']), external=ref['external'],
             placebo=p95, advantage=result['advantage'], worst=result['worst'])
    r.update({arm: details[arm]['rate'] for arm in ARMS})
    check(r['actions'] == r['slots'] + r['contradictory'], 'Signed labels')
    other = max(r[k] for k in ('contrast', 'scale', 'external', 'constant', 'placebo'))
    r['passed'] = r['worst'] > 1.e-12 and r['item'] > other + 1.e-12
    return r, np.array(placebo)
