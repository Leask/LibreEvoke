"""Bound signed-atom concentrations without resolving ambiguous ties."""

import numpy as np

from l1_encode import check
from l127_router import match
from l1169_slotbounds import inward, lookup
from l1176_lossmass import account

EPS = 1.e-13
FIELDS = ('gained', 'lost', 'up_gain', 'up_loss', 'lower', 'upper', 'unknown')


def identify(q, doc, keys, take, lex, scores):
    row, atom, w, old, post, code, _ = lookup(q, doc, keys, ~take)
    items = code // doc.shape[1]
    active = np.flatnonzero(take)
    sem = np.zeros(len(keys))
    sem[active] = match(q, doc, keys[active])
    base, result, reverse = (scores[k] for k in ('live', 'effect', 'effect_reverse'))
    check(np.array_equal(base[take], lex[take] + sem[take]), 'Base score')
    changed = take & (result != base)
    check(np.array_equal(changed, take & (reverse != base)), 'Underflow')
    check((np.abs(result[changed] - base[changed]) > EPS).all(), 'Indeterminate sign')
    count = np.bincount(keys[changed, 1], minlength=doc.shape[0])
    seen = np.bincount(post, weights=changed[row], minlength=len(code))
    number = np.zeros(doc.shape[0], int)
    found = []
    for sign in [1, -1]:
        # An item edits at most one posting. Missing keys have zero change.
        ok = np.ones(len(code), bool)
        for target, direction in ((result, sign), (reverse, -sign)):
            step = direction * inward(old, np.inf, direction)
            pred = lex[row] + (sem[row] + w * step)
            good = (np.abs(target[row] - pred) <= EPS) & ((pred != base[row]) == changed[row])
            np.logical_and.at(ok, post, good)
        valid = ok & (count[items] > 0) & (seen == count[items])
        owner = items[valid]
        number += np.bincount(owner, minlength=len(count))
        ids = code[valid] % doc.shape[1] + (sign < 0) * doc.shape[1]
        found.append(np.c_[owner, ids])
    check(np.array_equal(count > 0, number > 0), 'Missing candidate')
    candidates = np.vstack(found)
    owner, signed = candidates.T
    check(len(np.unique(owner)) == np.count_nonzero(count), 'Coverage')
    up = np.zeros(doc.shape[0], bool)
    up[owner] = signed < doc.shape[1]
    check(np.array_equal(up[owner], signed < doc.shape[1]), 'Conflicting signs')
    train = np.unique(keys[~take, 1])
    df = np.bincount(doc[train].indices, minlength=doc.shape[1]) / len(train)
    band = np.searchsorted([.02, .2], df[signed % doc.shape[1]], side='right')
    return np.c_[candidates, band], dict(visible=int((number > 0).sum()), ambiguous=int((number > 1).sum()),
                                        maximum=int(number.max()))


def bounds(candidates, gain, loss, width):
    owner, signed, band = candidates.T
    n = np.bincount(owner, minlength=len(gain))
    check((n[(gain + loss) > 0.] > 0).all(), 'Missing responsible action')
    certain = n[owner] == 1
    up = np.unique(owner[signed < width])
    lo = np.bincount(signed, loss[owner] * certain, minlength=2 * width)
    hi = np.bincount(signed, loss[owner], minlength=2 * width)
    leader = int(lo.argmax())
    hot = signed == leader
    contributors = hot & (loss[owner] > 0.)
    definite = contributors & certain
    check((lo <= hi).all() and hi.max() <= loss.sum(), 'Bounds')
    bins = []
    for y in (gain, loss):
        known = np.bincount(band[certain], y[owner[certain]], minlength=3)
        bins.append([*known.tolist(), float(y[n > 1].sum())])
        check(sum(bins[-1]) == y.sum(), 'Band mass')
    top = None
    if lo.max() > 0:
        top = dict(up=leader < width, items=int(definite.sum()), possible=int(contributors.sum()),
                   gain=float(gain[owner[hot & certain]].sum()), max_gain=float(gain[owner[hot]].sum()),
                   max_loss=float(hi[leader]))
    return dict(gained=float(gain.sum()), lost=float(loss.sum()), up_gain=float(gain[up].sum()),
                up_loss=float(loss[up].sum()), lower=float(lo.max()), upper=float(hi.max()),
                unknown=bins[1][-1], bins=bins, top=top)


def analyze(keys, rows, scores, candidates, n, width, checkin):
    _, _, credit = account(scores['live'][rows], scores['effect'][rows])
    ids = keys[rows, 1].ravel()
    gain = np.bincount(ids, np.maximum(credit.ravel(), 0.), minlength=n)
    loss = np.bincount(ids, np.maximum(-credit.ravel(), 0.), minlength=n)
    r = bounds(candidates, gain, loss, width)
    check(r['gained'] == checkin['won'] and r['lost'] == checkin['lost'], 'Ordinary ledger')
    check(r['up_loss'] == checkin['raised'], 'Sign ledger')
    return r
