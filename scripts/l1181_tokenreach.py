"""Separate token nomination capacity from item selection and signing."""

import numpy as np

from l1_encode import check
from l127_router import match
from l1169_slotbounds import capacity, guards, inward, lookup
from l1170_slotpack import edit, pack, plans, tally

ARMS = ('all', 'mapped', 'peak', 'two', 'exposure')
FIELDS = ('isolated', 'certified', 'net', 'moves', 'links', 'broken')


def crown(token, weight, valid):
    loc = np.flatnonzero(valid)
    ids = token[loc]
    check((ids >= 0).all(), 'Unknown token')
    value = weight[loc]
    best = np.full(int(token.max()) + 1, -np.inf)
    np.maximum.at(best, ids, value)
    ties = loc[value == best[ids]]
    first = np.full(len(best), len(token))
    np.minimum.at(first, token[ties], ties)
    flags = np.zeros(len(token), bool)
    flags[first[first < len(token)]] = True
    return flags


def masks(doc, token, exposure):
    mapped = token >= 0
    peak = crown(token, doc.data, mapped)
    two = peak | crown(token, doc.data, mapped & ~peak)
    weighted = crown(token, doc.data * exposure[doc.indices], mapped)
    return dict(all=np.ones(len(token), bool), mapped=mapped, peak=peak, two=two, exposure=weighted)


def slots(doc, items, atoms):
    if not len(items):
        return np.array([], dtype=int)
    locator = doc.copy()
    locator.data = np.arange(1, doc.nnz + 1, dtype=np.int32)
    out = np.asarray(locator[items, atoms]).ravel() - 1
    check((out >= 0).all() and np.array_equal(doc.indices[out], atoms), 'Unknown action')
    return out


def protected(q, doc, keys, tasks, take, scores, lex, links, flags):
    view = lookup(q, doc, keys, take)
    cap = capacity(view, guards(tasks, scores))
    entries = plans(keys, tasks['dual'], scores, view, cap)['fixed']
    items, atoms = np.array([r[0][:2] for r in entries]).T
    pos = slots(doc, items, atoms)
    out = {}
    for k in ARMS:
        kept = [r for r, use in zip(entries, flags[k][pos]) if use]
        moves, cert = pack(kept)
        changed = edit(doc, moves)
        after = np.full_like(scores, np.nan)
        after[~take] = lex[~take] + match(q, changed, keys[~take])
        r = tally(tasks, scores, after, cert)
        rows = tasks['dual'][cert, 0]
        r.update(moves=len(moves), up=sum(a[2] == 1 for a in moves),
                 isolated=len({x[2] for x in kept}), certified=len(cert), links=len(np.unique(links[rows])))
        check(r['broken'] == 0 and r['won'] >= len(cert), 'Unsafe replay')
        out[k] = r
    return out


def replay(q, doc, keys, take, lex, dual, peak, signed, scores, name):
    items = np.unique(keys[take, 1])
    check(len(items) == len(signed), 'Item order')
    mask = signed != 0
    owner = items[mask]
    col = np.abs(signed[mask]) - 1
    sign = np.sign(signed[mask])
    pos = slots(doc, owner, col)
    check(peak[pos].all(), 'Non-maximal action')
    change = sign * inward(doc.data[pos].astype(float), np.inf, sign)
    mat = edit(doc, list(zip(owner, col, sign, change)))
    y = lex[take] + match(q, mat, keys[take])
    check(np.array_equal(y, scores[name][take]), 'Action score drift')
    visible = y != scores['live'][take]
    a, b = dual[:, ::2], dual[:, 1::2]
    zero = (scores['live'][a] > scores['live'][b]).all(1)
    post = (scores[name][a] > scores[name][b]).all(1)
    return dict(moves=len(owner), visible=len(np.unique(keys[take, 1][visible])),
                keys=int(visible.sum()), gained=int((post & ~zero).sum()), lost=int((zero & ~post).sum()))


def decision(history):
    nums = np.array([[r['results'][k]['isolated'] for k in ARMS] for r in history.values()])
    all_slots, mapped, peak, two, _ = nums.T
    check(((peak <= two) & (two <= mapped) & (mapped <= all_slots)).all(), 'Nesting')
    if (2 * mapped < all_slots).all():
        return 'missing'
    if (2 * peak < mapped).all():
        return 'pair' if (2 * (two - peak) >= mapped - peak).all() else 'posting'
    return 'inconclusive'
