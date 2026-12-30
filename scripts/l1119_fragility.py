"""Exact link omission of fixed predictions, not upstream retraining."""

import numpy as np

from l1_encode import check
from l1118_switches import PANELS, WORDS, choose


def contribution(z, rows, groups, links, count, dual=False):
    """By link: successes, sum of component rates, mean of rates."""
    ids, ix, n = np.unique(groups, return_inverse=True, return_counts=True)
    cid = links[ids]
    size = np.bincount(cid, minlength=count)
    shape = (count, z.shape[1], 3)
    win = np.zeros(shape)
    net = np.zeros(shape) if dual else None
    denom = np.column_stack([np.bincount(cid, n, minlength=count), size, size > 0])
    for j in range(z.shape[1]):
        v = z[:, j]
        good = v[rows[:, 0]] > v[rows[:, 1]]
        if rows.shape[1] == 4:
            good &= v[rows[:, 2]] > v[rows[:, 3]]
        if dual:
            bad = v[rows[:, 0]] < v[rows[:, 1]]
            bad &= v[rows[:, 2]] < v[rows[:, 3]]
        for dest in ([win, net] if dual else [win]):
            y = good if dest is win else .5 * (good.astype(int) - bad)
            hits = np.bincount(ix, y, minlength=len(n))
            dest[:, j, 0] = np.bincount(cid, hits, minlength=count)
            dest[:, j, 1] = np.bincount(cid, hits / n, minlength=count)
            dest[:, j, 2] = dest[:, j, 1] / size.clip(min=1)
    if dual:
        return np.concatenate([win, net], axis=2), np.tile(denom, (1, 2))
    return win, denom


def by_link(db, panels, base, delta, lexical, raw):
    links = np.asarray(db['links'])
    keys = np.unique(np.concatenate([links[db['group'][r[:, 0]]] for r, _ in panels.values()]))
    local = np.searchsorted(keys, links)
    stats = np.empty((len(keys), 513, 12))
    denom = np.empty((len(keys), 12))
    for start in range(0, 513, 16):
        stop = min(start + 16, 513)
        if start < 512:
            z = lexical[:, None] + (base[:, None] + delta @ WORDS[start:stop].T)
        else:
            z = (lexical + raw)[:, None]
        for k, name in enumerate(PANELS):
            rows, _ = panels[name]
            data, mass = contribution(z, rows, db['group'][rows[:, 0]],
                                      local, len(keys), name == 'dual')
            sl = slice(3 * k, 3 * k + mass.shape[1])
            stats[:, start:stop, sl] = data
            denom[:, sl] = mass
    check(np.isfinite(stats).all() and (denom.sum(0) > denom.max(0)).all(), 'Singleton task')
    return stats, denom


def accept(gap):
    return (gap[:, :6] >= 0.).all(1) & (gap[:, 6:] > 0.).all(1)


def coverage(gap):
    allowed = np.column_stack([gap[:, :6] >= 0., gap[:, 6:] > 0.])
    count = int(accept(gap).sum())
    relax = [int(np.delete(allowed, j, axis=1).all(1).sum()) - count for j in range(12)]
    rank = allowed[:, 6:]
    columns = [[0], [3], [0, 3], [1, 4], [2, 5], list(range(6))]
    return dict(positive=[int(rank[:, c].all(1).sum()) for c in columns],
                safe=count, relax=relax, best=gap[:, 6:].max(0).tolist())


def audit(stats, denom, previous):
    total = stats.sum(0)
    size = denom.sum(0)
    scores = total / size
    gap = np.round(scores[:-1] - scores[-1], 12)
    selected = choose(scores[:-1], scores[-1], 'guard')
    for k in ('word', 'positive', 'feasible', 'strict'):
        check(selected[k] == previous[k], 'Replay ' + k)
    check(np.max(abs(np.subtract(selected['train'], previous['train']))) < 1.e-9, 'Replay gap')
    orig = selected['word']
    stable = accept(gap)
    decisions = []
    for part, mass in zip(stats, denom, strict=True):
        other = (total - part) / (size - mass)
        trial = choose(other[:-1], other[-1], 'guard')
        reduced = np.round(other[:-1] - other[-1], 12)
        valid = accept(reduced)
        check(int(valid.sum()) == trial['positive'], 'Eligibility')
        stable &= valid
        decisions.append(dict(word=trial['word'], positive=trial['positive'],
                              lost=bool(orig >= 0 and not valid[orig]),
                              feasible=int(trial['feasible'])))
    changed = sum(v['word'] != orig for v in decisions)
    heavy = int(denom[:, 6].argmax())
    return dict(word=orig, n=len(decisions), totals=size.tolist(),
                stats=coverage(gap), changes=changed, robust=int(stable.sum()),
                lost=sum(v['lost'] for v in decisions),
                abstain=sum(v['word'] < 0 for v in decisions),
                heavy=int(denom[heavy, 6]), without=decisions[heavy], decisions=decisions)
