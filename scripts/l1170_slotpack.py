"""Pack compatible one-slot edits with explicit stationary endpoints."""

from collections import Counter

import numpy as np

from l1_encode import check
from l127_router import match
from l1169_slotbounds import actions, capacity, guards, inward, lookup, targets

ARMS = ('adaptive', 'fixed', 'strong', 'exposure')
FIELDS = ('moves', 'won', 'lost', 'net', 'broken', 'agree', 'ordinary')


def plans(keys, rows, scores, view, cap):
    k, col, _, old, _, _, _ = view
    _, ids, win, lose, need = targets(rows, scores)
    plans = {'adaptive': [], 'fixed': []}
    for j, ix, pos, move, stages in actions(view, cap, ids, win, lose, need, .5):
        ok = stages[:, -1]
        sign = 1 - 2 * j
        desired = sign * inward(old[pos], np.inf, sign)
        for t in np.flatnonzero(ok):
            i = pos[t]
            d = keys[k[i], 1]
            a, b = keys[rows[ix[t], :2], 1]
            check(d in (a, b) and a != b, 'Endpoint')
            action = (int(d), int(col[i]), sign, float(move[t]))
            entry = (action, int(b if a == d else a), int(ix[t]))
            plans['adaptive'].append(entry)
            if move[t] == desired[t]:
                plans['fixed'].append(entry)
    return plans


def pack(entries):
    weight = Counter(k for k, _ in {(k, t) for k, _, t in entries})
    assigned, proven = {}, set()
    for action, other, t in sorted(entries, key=lambda r: (-weight[r[0]], *r[0], r[2])):
        d = action[0]
        if assigned.get(d, action) != action or assigned.get(other) is not None:
            continue
        assigned[d] = action
        assigned[other] = None
        proven.add(t)
    moves = [v for v in assigned.values() if v is not None]
    return moves, np.array(sorted(proven), dtype=int)


def replace(doc, moves, factor):
    out = []
    for d, _, sign, _ in moves:
        sl = slice(doc.indptr[d], doc.indptr[d + 1])
        c, x = doc.indices[sl], doc.data[sl].astype(float)
        active = np.flatnonzero(x > 0.)
        rank = x[active] * factor[c[active]]
        i = active[np.lexsort((c[active], -rank))[0]]
        delta = inward(x[[i]], np.inf, sign)[0]
        check(delta > 0., 'Quantized to zero')
        out.append((d, int(c[i]), sign, float(sign * delta)))
    return out


def edit(doc, moves):
    result = doc.copy()
    if not moves:
        return result
    row, col, sign, delta = map(np.array, zip(*moves))
    check(len(row) == len(np.unique(row)) and (delta * sign > 0.).all(), 'Conflicting moves')
    old = np.asarray(doc[row, col]).ravel().astype(float)
    new = old + delta
    check((old > 0.).all() and (new > 0.).all() and np.array_equal(new, new.astype('e')), 'Support')
    result[row, col] = new
    check(np.array_equal(np.asarray(result[row, col]).ravel(), new), 'Replay')
    check(np.array_equal(result.indices, doc.indices) and np.array_equal(result.indptr, doc.indptr), 'Layout')
    return result


def tally(tasks, scores, after, cert):
    stats = dict(broken=0)
    for name, r in tasks.items():
        a, b = r[:, ::2], r[:, 1::2]
        x, y = scores[a] > scores[b], after[a] > after[b]
        stats['broken'] += int((x & ~y).sum())
        before, now = x.all(1), y.all(1)
        gain = now & ~before
        loss = before & ~now
        if name == 'dual':
            check(gain[cert].all(), 'Broken certificate')
            stats.update(won=int(gain.sum()), lost=int(loss.sum()), net=int(gain.sum() - loss.sum()))
        else:
            stats[name] = int(gain.sum() - loss.sum())
    return stats


def study(q, doc, keys, scores, lex, tasks, take, links, prior):
    rows = tasks['dual']
    view = lookup(q, doc, keys, take)
    cap = capacity(view, guards(tasks, scores))
    proposals = plans(keys, rows, scores, view, cap)
    train = np.unique(keys[~take, 0])
    exposure = np.asarray(q[train].astype(float).mean(0)).ravel()
    results, saved = {}, {}
    for arm in ARMS:
        if arm in proposals:
            items = proposals[arm]
            moves, cert = pack(items)
            isolated = len({r[2] for r in items})
            if arm == 'fixed':
                fixed = moves
            else:
                check(isolated == prior['results']['half']['stored'], 'Prior reach')
        else:
            factor = exposure if arm == 'exposure' else np.ones_like(exposure)
            moves = replace(doc, fixed, factor)
            cert, isolated = np.array([], int), None
        changed = edit(doc, moves)
        after = np.full_like(scores, np.nan)
        after[~take] = lex[~take] + match(q, changed, keys[~take])
        r = results[arm] = tally(tasks, scores, after, cert)
        r.update(moves=len(moves), certified=len(cert), isolated=isolated,
                 links=len(np.unique(links[rows[cert, 0]])), up=sum(a[2] == 1 for a in moves))
        if arm in proposals:
            check(r['broken'] == 0 and r['won'] >= len(cert), 'Joint protection')
        else:
            check([m[::2] for m in moves] == [m[::2] for m in fixed], 'Control resources')
        saved[arm] = np.array([r[k] for k in FIELDS])
    fixed = results['fixed']
    passed = (fixed['certified'] * 4 >= results['adaptive']['isolated'] and fixed['links'] >= 10
              and fixed['net'] > max(results[k]['net'] for k in ('strong', 'exposure')))
    return dict(n=len(rows), results=results, passed=passed), saved
