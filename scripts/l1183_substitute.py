"""Check whether protected proposal labels can be swapped independently."""

from collections import defaultdict

import numpy as np

from l1_encode import check
from l127_router import match
from l1169_slotbounds import capacity, expand, guards, lookup
from l1170_slotpack import edit, pack, plans, tally
from l1181_tokenreach import crown, slots

FIELDS = ('moves', 'certified', 'union', 'intersection', 'ambiguous', 'links',
          'unsafe_union', 'collateral', 'substituted', 'forced', 'net')


def alternatives(entries, moves, cert):
    by_item = defaultdict(set)
    covers = defaultdict(set)
    chosen = {x[0]: x for x in moves}
    for action, other, target in entries:
        d = action[0]
        if d in chosen:
            by_item[d].add(action)
            if other not in chosen:
                covers[action].add(target)
    required = {d: covers[a] for d, a in chosen.items()}
    check(all(required.values()), 'Unused label')
    union = set().union(*required.values())
    check(union == set(cert) and sum(map(len, required.values())) == len(cert), 'Certificate assignment')
    safe = {d: sorted(a for a in by_item[d] if targets <= covers[a]) for d, targets in required.items()}
    check(all(a in safe[d] for d, a in chosen.items()), 'Lost original action')
    return {d: sorted(v) for d, v in by_item.items()}, safe, required


def extremes(q, doc, keys, take, scores, lex, options):
    flat = [a for choices in options.values() for a in choices]
    owners = np.array([a[0] for a in flat])
    changed = edit(doc[owners], [(i, *a[1:]) for i, a in enumerate(flat)])
    train = np.flatnonzero(~take)
    ordered = train[np.argsort(keys[train, 1])]
    sizes = np.bincount(keys[train, 1], minlength=doc.shape[0])
    check((sizes[owners] > 0).all(), 'Nontraining item')
    ids, offset = expand(np.r_[0, sizes.cumsum()], owners)
    k = ordered[offset]
    check(np.array_equal(keys[k, 1], owners[ids]), 'Exposure map')
    value = lex[k] + match(q, changed, np.c_[keys[k, 0], ids])
    low, high = scores.copy(), scores.copy()
    low[k], high[k] = np.inf, -np.inf
    np.minimum.at(low, k, value)
    np.maximum.at(high, k, value)
    check((low[train] <= high[train]).all(), 'Missing action')
    return low, high


def guaranteed(tasks, base, low, high):
    broken = 0
    for name, rows in tasks.items():
        a, b = rows[:, ::2], rows[:, 1::2]
        old, ok = base[a] > base[b], low[a] > high[b]
        broken += int((old & ~ok).sum())
        if name == 'dual':
            gain = ok.all(1) & ~old.all(1)
    check(broken == 0, 'Originally correct side at risk')
    return gain


def audit(q, doc, keys, tasks, take, base, lex, links, token, prior):
    view = lookup(q, doc, keys, take)
    cap = capacity(view, guards(tasks, base))
    entries = plans(keys, tasks['dual'], base, view, cap)['fixed']
    items, atoms = np.array([r[0][:2] for r in entries]).T
    peak = crown(token, doc.data, token >= 0)
    entries = [e for e, keep in zip(entries, peak[slots(doc, items, atoms)]) if keep]
    moves, cert = pack(entries)
    rows = tasks['dual']
    union, safe, required = alternatives(entries, moves, cert)
    multi = [d for d, choices in safe.items() if len(choices) > 1]
    affected = {links[rows[t, 0]] for d in multi for t in required[d]}

    def run(x):
        result = np.full_like(base, np.nan)
        result[~take] = lex[~take] + match(q, edit(doc, x), keys[~take])
        return tally(tasks, base, result, cert)

    original = run(moves)
    original.update(moves=len(moves), up=sum(a[2] == 1 for a in moves),
                    isolated=len({x[2] for x in entries}), certified=len(cert),
                    links=len(np.unique(links[rows[cert, 0]])))
    check(original == prior, 'Historical packing')
    candidate = [next((b for b in safe[a[0]] if b != a), a) for a in moves]
    new = run(candidate)
    check(new['broken'] == 0, 'Substitution safety')
    raw, intersection = [guaranteed(tasks, base, *extremes(q, doc, keys, take, base, lex, v))
                         for v in (union, safe)]
    check(intersection[cert].all() and (intersection >= raw).all(), 'Joint guarantee')
    forced = int(intersection.sum())
    check(forced <= min(original['net'], new['net']), 'Inconsistent bound')
    return dict(moves=len(moves), certified=len(cert), union=sum(map(len, union.values())),
                intersection=sum(map(len, safe.values())), ambiguous=len(multi), links=len(affected),
                unsafe_union=int((~raw[cert]).sum()), collateral=original['net'] - forced,
                substituted=new['net'], forced=forced, net=original['net'],
                passed=4 * len(multi) >= len(moves) and len(affected) >= 10)
