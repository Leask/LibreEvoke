"""Trace feasible repairs through the signed direction and nomination."""

import numpy as np

from l1_encode import check
from l127_router import match
from l1147_cone import tasks
from l1173_sloteffect import (SEED, center, choose, effects, encode, fit, normalize,
                             prepare_hits, response)
from l1169_slotbounds import capacity, guards, lookup
from l1170_slotpack import edit, pack, plans, tally
from l1180_actionvalue import record, select
from l1181_tokenreach import crown, slots
from l1182_eligible import separate
from l1188_headroom import opportunities

FIELDS = ('targets', 'idle', 'peak', 'packed', 'won', 'links', 'actions', 'items',
          'local', 'external', 'up', 'advantage', 'worst', 'aligned', 'unanimous', 'first')


def rebuild(db, paired, keys, q, doc, lex, take, states, fold, prior):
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

    sa = np.full(len(keys), np.nan)
    sb = sa.copy()
    incumbent = None
    for dest, (slot, sign, valid, agree) in [(sa, a), (sb, b)]:
        mat, _ = encode(doc, token, (slot, sign, valid & mask, agree), True)
        dest[~take] = lex[~take] + match(q, mat, keys[~take])
        if dest is sa:
            incumbent = mat
    idle = np.zeros_like(mask)
    idle[train[old == 0]] = True
    raw = heads[:, :8] * norm[:8]
    return incumbent, idle, peak, sa, sb, added, x, coef, raw, weight


def without_group(h, owner, weight, coef, raw, group, needed):
    """Subtract direct label contributions only. Keep all upstream fits frozen."""
    ids = group[owner]
    train = np.flatnonzero(coef.any(1))
    seen = np.flatnonzero(needed[owner])
    out = np.zeros_like(coef)
    for g in np.unique(ids[seen]):
        rows = train[ids[train] == g]
        rest = raw.copy()
        for start in range(0, len(rows), 8192):
            part = rows[start:start + 8192]
            rest -= normalize(h[part]).T @ coef[part]
        norm = np.linalg.norm(rest, axis=0)
        check((norm > np.linalg.norm(raw, axis=0) * 1.e-10).all(), 'No external direction')
        pos = seen[ids[seen] == g]
        _, compact = np.unique(owner[pos], return_inverse=True)
        out[pos] = response(h[pos], compact, weight[pos], rest / norm)
    return out


def balanced(items, links, sign, vote):
    ids, row, n = np.unique(items, return_inverse=True, return_counts=True)
    _, group, size = np.unique(links[ids], return_inverse=True, return_counts=True)
    check(len(size) >= 2, 'Need distinct linked groups')
    correct = .5 + .5 * np.sign(sign * vote)
    baseline = (sign > 0).astype(float)

    def mean(x):
        return np.bincount(group, np.bincount(row, x) / n) / size

    score, up = mean(correct), mean(baseline)
    gap = np.stack([score - up, score - (1. - up)])
    worst = (gap.sum(1) - gap.max(1)) / (len(size) - 1)
    return dict(rate=float(score.mean()), up=float(up.mean()), links=len(size),
                advantage=float(gap.mean(1).min()), worst=float(worst.min()))


def funnel(doc, token, work, location, links, x):
    d, sign, target = (np.array(v) for v in zip(*[(m[0], m[2], t) for m, _, t in work]))
    unique = np.unique(np.c_[d, location, sign], axis=0)
    vote = x[token[unique[:, 1]]].sum(1)
    rates = balanced(unique[:, 0], links, unique[:, 2], vote)
    signed = x[token[location]] * sign[:, None]
    best, chosen, valid, ok = select(doc, token, x, 0.)
    winner = (location == best[d]) & (chosen[d] == sign) & valid[d] & ok[d]
    agree = (signed > 0.).all(1)
    check((~winner | agree).all(), 'Non-unanimous winner')
    steps = [signed.sum(1) > 0., agree, winner, signed.sum(1) < 0., (signed < 0.).all(1)]
    counts = [[len(np.unique(target[m])), len(np.unique(links[d[m]]))] for m in steps]
    return dict(actions=len(unique), items=len(np.unique(d)), stages=counts, **rates)


def audit(db, keys, q, lex, take, state, groups, rebuilt, reference):
    token, owner, h = state
    doc, idle, peak, a, b, added, x, coef, raw, weight = rebuilt
    links = db['links'][db['group']]
    rows = groups['dual']
    prior, _, _ = opportunities(groups, keys[:, 1], links[rows[:, 0]], a, b, added)
    check(prior == reference, 'Binary gate drift')
    item_group = np.full(doc.shape[0], -1, int)
    item_group[keys[~take, 1]] = links[~take]
    check(np.array_equal(item_group[keys[~take, 1]], links[~take]), 'Mixed link product')
    view = lookup(q, doc, keys, take)
    cap = capacity(view, guards(groups, a))
    all_moves = plans(keys, rows, a, view, cap)['fixed']
    free = [e for e in all_moves if idle[e[0][0]]]
    check(len(free) > 0, 'No idle repairs')
    items, atoms = np.array([m[:2] for m, _, _ in free]).T
    pos = slots(doc, items, atoms)
    work = [e for e, yes in zip(free, peak[pos]) if yes]
    location = pos[peak[pos]]
    moves, cert = pack(work)
    changed = edit(doc, moves)
    score = np.full_like(a, np.nan)
    score[~take] = lex[~take] + match(q, changed, keys[~take])
    actual = tally(groups, a, score, cert)
    check(actual['broken'] == 0 and actual['won'] >= len(cert), 'Unsafe repair')
    needed = np.zeros_like(idle)
    needed[items[peak[pos]]] = True
    y = without_group(h, owner, weight, coef, raw, item_group, needed)
    local, ext = [funnel(doc, token, work, location, item_group, data) for data in (x, y)]
    check(local['stages'][2][0] <= prior['ceiling'], 'Selector not covered')

    def targets(entries):
        return len({e[2] for e in entries})

    return dict(targets=targets(all_moves), idle=targets(free), peak=targets(work),
                packed=len(cert), won=actual['won'], links=ext['links'], actions=ext['actions'],
                items=ext['items'], local=local['rate'], external=ext['rate'], up=ext['up'],
                advantage=ext['advantage'], worst=ext['worst'], aligned=ext['stages'][0][0],
                unanimous=ext['stages'][1][0], first=ext['stages'][2][0],
                inside=local['stages'], outside=ext['stages'],
                passed=ext['links'] >= 10 and ext['worst'] > 1.e-12)
