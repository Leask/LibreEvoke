"""Upper bounds on rejection-only policies with signed-class evidence."""

import numpy as np

from l1_encode import check
from l1169_slotbounds import EPS, expand, inward, lookup
from l1174_signcredit import value

LEVELS = ('any', 'one', 'two')
FIELDS = ('visible', 'ordinary', 'worst', 'gain', 'loss', 'ceiling', 'net')


def witnesses(q, doc, keys, take, base, rows, links):
    check(not take[rows].any(), 'Held witness')
    check((links[rows] == links[rows[:, :1]]).all(), 'Mixed links')
    _, atom, w, old, _, _, ptr = lookup(q, doc, keys, take)
    gap = base[rows[:, ::2]] - base[rows[:, 1::2]]
    bad = np.flatnonzero((gap <= 0.).any(1))
    col = 2 * np.argmax(gap[bad] <= 0., axis=1)
    need = -gap[bad, col // 2]
    out = []
    for side in (0, 1):
        row, pos = expand(ptr, rows[bad, col + side])
        step = w[pos] * inward(old[pos], np.inf, 1 - 2 * side)
        ok = step + EPS >= need[row]
        pairs = np.c_[atom[pos[ok]], links[rows[bad[row[ok]], 0]]]
        ids = np.unique(pairs, axis=0)[:, 0]
        out.append(np.bincount(ids, minlength=doc.shape[1]))
    return np.concatenate(out)


def envelope(keys, scores, rows, enabled):
    items = keys[rows, 1]
    first = items == items[:, :1]
    check((~first[:, 1]).all() and (first | (items == items[:, 1:2])).all(), 'Endpoints')
    zero = scores['live'][rows]
    pred = np.where(enabled[items], scores['effect'][rows], zero)
    states = [value(a, b, first, True).astype(int)
              for a in (zero, pred) for b in (zero, pred)]
    return states[0], states[-1], np.maximum.reduce(states)


def diagnose(db, keys, scores, take, candidates, support, n):
    from l1178_atomcenter import tail

    rows = db['dual']
    rows = rows[take[rows[:, 0]]]
    check(take[rows].all(), 'Mixed scope')
    owner, signed, _ = candidates.T
    check(len(owner) == len(np.unique(owner)), 'Ambiguous')
    result, saved = {}, {}
    for i, k in enumerate(LEVELS):
        enabled = np.zeros(n, bool)
        enabled[owner] = support[signed] >= i
        pred = np.where(enabled[keys[:, 1]], scores['effect'], scores['live'])
        if not i:
            check(np.array_equal(pred[take], scores['effect'][take]), 'Proposal coverage')
        t = tail(db, take, scores['live'], pred)
        base, fixed, best = envelope(keys, scores, rows, enabled)
        check((best >= base).all() and (best >= fixed).all(), 'Not upper')
        if i:
            check((best <= saved[LEVELS[i - 1]]).all(), 'Non-nested')
        delta = fixed[:, 0] - base[:, 0]
        w, p = (best - base).sum(0)
        result[k] = dict(visible=int(enabled.sum()), ordinary=t['won'] - t['lost'],
                         worst=t['worst'], gain=int((delta > 0).sum()), loss=int((delta < 0).sum()),
                         ceiling=int(w), net=int(p), classes=int(len(np.unique(signed[enabled[owner]]))))
        saved[k] = best
    return result, saved


def summarize(y, group, links):
    ids, ix, count = np.unique(group, return_inverse=True, return_counts=True)
    _, cluster, sizes = np.unique(links[ids], return_inverse=True, return_counts=True)
    out = []
    for col in y.T:
        avg = np.bincount(ix, col) / count
        macro = np.bincount(cluster, avg) / sizes
        out.append([int(col.sum()), float(avg.mean()), float(macro.mean())])
    return out


def audit(db, prior, upper):
    groups = db['group'][db['dual'][:, 0]]
    outside = db['block'][db['dual'][:, 0]] != 0
    full = np.ones(len(groups), bool)
    tables = {}
    for scope, mask in [('tables', full), ('outside', outside)]:
        arms = prior[scope]['dual']['arms']
        target = np.maximum.reduce(list(arms.values()))
        bounds = {k: summarize(v[mask], groups[mask], db['links']) for k, v in upper.items()}
        gate = {k: bool((np.array(x) > target + 1.e-12).all()) for k, x in bounds.items()}
        check((np.array(bounds['any']) + 1.e-12 >= arms['effect']).all(), 'Original policy')
        tables[scope] = dict(target=target.tolist(), bounds=bounds, gate=gate)
    return tables
