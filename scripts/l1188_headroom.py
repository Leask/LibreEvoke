"""TRAIN-only residual opportunities beyond the L1.182 incumbent."""

import numpy as np

from l1_encode import check
from l127_router import match
from l1147_cone import tasks
from l1173_sloteffect import (SEED, center, choose, effects, encode, fit,
                             prepare_hits, response)
from l1180_actionvalue import record, select
from l1181_tokenreach import crown
from l1182_eligible import separate
from l1187_bridge import worlds

FIELDS = ('added', 'visible', 'banned', 'conflict', 'ceiling', 'breadth',
          'raw_won', 'raw_lost', 'safe_won', 'positive', 'certified', 'links',
          'largest', 'verified', 'broken')


def retrace(db, paired, keys, q, doc, lex, take, states, fold, prior):
    token, owner, h = states
    train = np.unique(keys[~take, 1])
    mask = np.zeros(doc.shape[0], bool)
    mask[train] = True
    check(not mask[keys[take, 1]].any(), 'Held product')
    sem = np.full(len(keys), np.nan)
    sem[~take] = match(q, doc, keys[~take])
    design, pos, delta = prepare_hits(q, doc, keys, take)
    effect, _ = effects(design, delta, tasks(db, paired, ~take), sem, lex)
    peak = crown(token, doc.data, token >= 0)
    target, _ = separate(token, pos, peak, effect[0] - effect[1])
    weight, coef = center(doc, token, owner, pos, target)
    heads, norm = fit(h, owner, coef, mask, SEED + fold)
    check(np.array_equal(norm, prior['norm']), 'Supervision drift')
    x = response(h, owner, weight, heads)[:, :8]
    a = choose(doc, token, x)
    b = select(doc, token, x, 0.)
    old, new = (record(doc, choice, train) for choice in (a, b))
    check(np.all((old == 0) | (old == new)), 'Incumbent displaced')
    added = np.zeros_like(mask)
    added[train[old != new]] = True

    def score(choice):
        slot, sign, valid, agree = choice
        mat, _ = encode(doc, token, (slot, sign, valid & mask, agree), True)
        out = np.full(len(keys), np.nan)
        out[~take] = lex[~take] + match(q, mat, keys[~take])
        return out

    def replay(allow):
        slot, sign, valid, agree = b
        return score((slot, sign, valid & (~added | allow), agree))

    return score(a), score(b), added, replay


def protect(groups, owner, old, new, active):
    left, right = (np.concatenate([r[:, j::2].ravel() for r in groups.values()])
                   for j in (0, 1))
    x, y = owner[left], owner[right]
    check((x != y).all(), 'Self comparison')
    keep = old[left] > old[right]
    valid = active.copy()
    valid[x[keep & (new[left] <= old[right])]] = False
    valid[y[keep & (old[left] <= new[right])]] = False
    banned = int(active.sum() - valid.sum())
    conflict = keep & valid[x] & valid[y] & (new[left] <= new[right])
    valid[x[conflict]] = False
    valid[y[conflict]] = False
    both = np.where(valid[owner], new, old)
    low, high = np.minimum(old, both), np.maximum(old, both)
    broken = int((keep & (low[left] <= high[right])).sum())
    check(broken == 0, 'Joint retention')
    return valid, banned, broken


def opportunities(groups, owner, links, old, new, active):
    rows = groups['dual']
    items = owner[rows]
    first = items == items[:, :1]
    check(((first | (items == items[:, 1:2])).all()
           and (first[:, ::2] != first[:, 1::2]).all()), 'Mixed products')
    changed = np.isfinite(old) & (old != new)
    check(active[owner[changed]].all(), 'Unscheduled score change')
    valid, banned, broken = protect(groups, owner, old, new, active)
    zero, x, y, raw = worlds(first, old[rows], new[rows])
    upper = ~zero & (x | y | raw)
    safe = np.where(valid[owner], new, old)
    _, u, v, joint = worlds(first, old[rows], safe[rows])
    check(not (zero & ~joint).any(), 'Incumbent loss')
    guaranteed = ~zero & joint & (u | v)
    positive = np.zeros_like(active)
    positive[items[guaranteed & u, 0]] = True
    positive[items[guaranteed & v, 1]] = True
    check(not (positive & ~valid).any(), 'Uncertified product')
    selected = np.where(positive[owner], new, old)
    verified = (selected[rows[:, ::2]] > selected[rows[:, 1::2]]).all(1)
    check(not ((zero | guaranteed) & ~verified).any(), 'Lost guarantee')
    _, count = np.unique(links[guaranteed], return_counts=True)
    r = dict(added=int(active.sum()), visible=len(np.unique(owner[changed])), banned=banned,
             conflict=int(active.sum() - banned - valid.sum()), ceiling=int(upper.sum()),
             breadth=len(np.unique(links[upper])), raw_won=int((~zero & raw).sum()),
             raw_lost=int((zero & ~raw).sum()), safe_won=int((~zero & joint).sum()),
             positive=int(positive.sum()), certified=int(guaranteed.sum()), links=len(count),
             largest=int(count.max(initial=0)), verified=int((~zero & verified).sum()), broken=broken)
    r['passed'] = r['links'] >= 10 and r['largest'] * 2 <= r['certified']
    return r, positive, selected
