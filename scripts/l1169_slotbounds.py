"""Finite posting repairs; one action at a time on TRAIN keys."""

import numpy as np

from l1_encode import check
from l127_router import match
from l156_response import hits
from l1167_offsetgraph import LEVELS, bounds, candidates, graph, protected

EPS = 1.e-12
BUDGET = .25
FIELDS = ('hit', 'budget', 'safe', 'stored', 'links', 'uniform', 'outside')


def training(db, paired, keys, take):
    raw = dict(dual=db['dual'], agree=paired['agree'][0], ordinary=db['ordinary'])
    tasks = {k: r[~take[r[:, 0]]] for k, r in raw.items()}
    check(not any(take[r].any() for r in tasks.values()), 'Held judgment')
    for r in tasks.values():
        check(np.all(keys[r[:, ::2], 0] == keys[r[:, 1::2], 0]), 'Mismatched query')
        check(np.all(keys[r[:, ::2], 1] != keys[r[:, 1::2], 1]), 'Repeated document')
    return tasks


def guards(tasks, scores):
    # Column zero bounds increases (the touched item lost); one bounds decreases.
    room = np.full((len(scores), 2), np.inf)
    for rows in tasks.values():
        a, b = rows[:, ::2].ravel(), rows[:, 1::2].ravel()
        gap = scores[a] - scores[b]
        ok = gap > 0.
        slack = np.maximum(gap[ok] - EPS, 0.)
        np.minimum.at(room[:, 0], b[ok], slack)
        np.minimum.at(room[:, 1], a[ok], slack)
    return room


def inward(old, limit, sign):
    value = old + sign * np.minimum(BUDGET * old, limit)
    f = np.finfo(np.float16)
    z = np.clip(value, f.smallest_subnormal, f.max).astype('e')
    bad = sign * (z.astype(float) - value) > 0.
    z[bad] = np.nextafter(z[bad], old[bad].astype('e'))
    delta = sign * (z.astype(float) - old)
    check(np.all((z > 0.) & (delta >= 0.) & (delta <= BUDGET * old)), 'Storage')
    return delta


def lookup(q, doc, keys, take):
    active = np.flatnonzero(~take)
    # Multiply in float64 so underflow cannot hide a joint occurrence.
    row, atom, w, base = hits(q.astype(float), doc.astype(float), keys[active])
    row = active[row]
    check((w > 0.).all() and (base > 0.).all(), 'Nonpositive hit')
    check(np.array_equal(base, base.astype('e')), 'Original storage')
    order = np.lexsort((atom, row))
    row, atom, w, base = (x[order] for x in (row, atom, w, base))
    code = keys[row, 1].astype(np.int64) * doc.shape[1] + atom
    unique, post = np.unique(code, return_inverse=True)
    ptr = np.r_[0, np.bincount(row, minlength=len(keys)).cumsum()]
    return row, atom, w, base, post, unique, ptr


def expand(ptr, keys):
    size = ptr[keys + 1] - ptr[keys]
    owner = np.repeat(np.arange(len(keys)), size)
    first = np.repeat(ptr[keys] - (size.cumsum() - size), size)
    return owner, first + np.arange(len(owner))


def targets(rows, scores):
    gap = scores[rows[:, ::2]] - scores[rows[:, 1::2]]
    solved = (gap > 0.).sum(1)
    ids = np.flatnonzero(solved == 1)
    col = 2 * gap[ids].argmin(1)
    win, lose = rows[ids, col], rows[ids, col + 1]
    return solved, ids, win, lose, scores[lose] - scores[win]


def offset(keys, doc, scores, tasks):
    data = [protected(keys, scores, tasks[k]) for k in LEVELS]
    g = graph(np.vstack([a for a, _ in data]), np.concatenate([b for _, b in data]), doc.shape[0])
    ids, src, dst, r, _ = candidates(keys, scores, tasks['dual'])
    valid = np.zeros(len(tasks['dual']), dtype=bool)
    valid[ids] = bounds(g, src, dst, r)[0]
    return ids, valid


def capacity(view, room):
    row, _, w, _, post, unique, _ = view
    cap = np.full((len(unique), 2), np.inf)
    for j in range(2):
        np.minimum.at(cap[:, j], post, room[row, j] / w)
    return cap


def actions(view, cap, ids, win, lose, need, fraction):
    _, _, w, value, post, _, ptr = view
    for j, key in enumerate((win, lose)):
        i, pos = expand(ptr, key)
        required = need[i] + EPS
        full = BUDGET * value[pos]
        allowed = np.minimum(full, fraction * cap[post[pos], j])
        sign = 1 - 2 * j
        delta = inward(value[pos], allowed, sign)
        stages = np.stack([np.ones(len(i), bool), w[pos] * full > required,
                           w[pos] * allowed > required, w[pos] * delta > required], axis=1)
        check(not (stages[:, 1:] & ~stages[:, :-1]).any(), 'Reachability')
        yield j, ids[i], pos, sign * delta, stages


def replay(q, doc, keys, scores, lex, room, view, sel, sign, movement):
    # Substitute each distinct FP16 action in all keys touching that posting.
    row, atom, w, old, post, unique, _ = view
    steps = np.zeros(len(row))
    if not len(sel):
        return steps
    change = np.zeros(len(unique))
    change[post[sel]] = movement
    check(np.array_equal(change[post[sel]], movement), 'One step per posting')
    loc = np.flatnonzero(change[post] != 0.)
    for start in range(0, len(loc), 1024):
        ix = loc[start:start + 1024]
        r = row[ix]
        x = doc[keys[r, 1]].copy()
        ids = np.arange(len(r))
        val = old[ix] + change[post[ix]]
        x[ids, atom[ix]] = val.astype('e')
        check(np.array_equal(np.asarray(x[ids, atom[ix]]).ravel(), val), 'Lost precision')
        actual = lex[r] + match(q, x, np.c_[keys[r, 0], ids])
        diff = steps[ix] = actual - scores[r]
        check(np.allclose(diff, w[ix] * change[post[ix]], atol=EPS / 10., rtol=0.), 'Score drift')
        check((np.abs(diff) <= room[r, sign] + EPS / 10.).all(), 'Broken protection')
        check((diff[room[r, sign] == 0.] == 0.).all(), 'Tiny margin')
    return steps


def study(q, doc, keys, scores, lex, tasks, take, links):
    rows = tasks['dual']
    solved, ids, win, lose, need = targets(rows, scores)
    isolated, common = offset(keys, doc, scores, tasks)
    room = guards(tasks, scores)
    view = lookup(q, doc, keys, take)
    cap = capacity(view, room)
    saved, results = {}, {}
    for name, fraction in [('full', 1.), ('half', .5)]:
        flags = np.zeros((len(rows), 2, 4), dtype=bool)
        rate = np.zeros((len(rows), 2))
        for j, ix, pos, movement, stages in actions(view, cap, ids, win, lose, need, fraction):
            np.logical_or.at(flags[:, j], ix, stages)
            ok = stages[:, -1]
            denom = np.maximum(np.bincount(ix, minlength=len(rows)), 1)
            rate[:, j] = np.bincount(ix[ok], minlength=len(rows)) / denom
            steps = replay(q, doc, keys, scores, lex, room, view, pos[ok], j, movement[ok])
            target = rows[ix[ok]]
            left, right = target[:, ::2], target[:, 1::2]
            gap = scores[left] - scores[right]
            check((gap.min(1) + (1 - 2 * j) * steps[pos[ok]] > 0.).all(), 'Missed target')
            # The other side was already strictly positive and covered by room.
        reach = flags.any(1)
        feasible = reach[:, -1]
        r = {k: int(v) for k, v in zip(FIELDS[:4], reach.sum(0))}
        r.update(links=len(np.unique(links[rows[feasible, 0]])), uniform=float(rate.max(1).sum()),
                 outside=int((feasible & ~common).sum()), beyond=int(feasible.sum() - feasible[isolated].sum()),
                 either=int(flags[:, :, -1].all(1).sum()))
        r['passed'] = r['links'] >= 10 and r['stored'] > 2 * r['uniform']
        results[name] = r
        saved[name] = np.stack([reach.sum(0), reach[common].sum(0)])
        if name == 'half':
            check(not (feasible & ~original).any(), 'Slack nesting')
        else:
            original = feasible
    return dict(n=len(rows), counts=np.bincount(solved, minlength=3).tolist(),
                isolated=len(isolated), common=int(common.sum()), results=results), saved
