"""Ordinary loss mass by endpoint and sensitivity to one rollback."""

import numpy as np

from l1_encode import check

FIELDS = ('won', 'lost', 'net', 'one', 'double', 'rollback', 'lower', 'raised')


def concentration(ids, mass):
    _, inv = np.unique(ids, return_inverse=True)
    counts = np.bincount(inv, weights=mass)
    p = np.sort(counts[counts > 0.])[::-1]
    if not len(p):
        return dict(n=0, top=0., effective=0., share=0., n80=0)
    q = p / p.sum()
    return dict(n=len(q), top=float(p[0]), effective=float(1. / (q @ q)), share=float(q[0]),
                n80=int(np.searchsorted(q.cumsum(), .8) + 1))


def account(old, new):
    before = (old[:, 0] > old[:, 1]).astype(int)
    first = (new[:, 0] > old[:, 1]).astype(int)
    second = (old[:, 0] > new[:, 1]).astype(int)
    final = (new[:, 0] > new[:, 1]).astype(int)
    diff = final - before
    revert = np.c_[second - final, first - final]
    share = .5 * np.c_[first - before - revert[:, 0], second - before - revert[:, 1]]
    share[diff == 0] = 0.
    check(np.array_equal(share.sum(1), diff) and (share * diff[:, None] >= 0.).all(), 'Flip mass')
    return diff, revert, share


def analyze(keys, rows, scores):
    q = keys[rows, 0]
    d = keys[rows, 1]
    check((q[:, 0] == q[:, 1]).all() and (d[:, 0] != d[:, 1]).all(), 'Ordinary pair')
    before = scores['live'][rows]
    after = scores['effect'][rows]
    diff, rollback, share = account(before, after)
    win, loss = diff > 0, diff < 0
    _, inv = np.unique(d.ravel(), return_inverse=True)
    recovery = np.bincount(inv, rollback.ravel())
    hurt = -share[loss]
    check((hurt[after[loss] == before[loss]] == 0.).all(), 'Charged static endpoint')
    both = (after[loss] != before[loss]).all(1)
    _, pair = np.unique(np.sort(d[loss], axis=1), axis=0, return_inverse=True)
    item = concentration(d[loss].ravel(), hurt.ravel())
    key = concentration(rows[loss].ravel(), hurt.ravel())
    query = concentration(q[loss, 0], np.ones(loss.sum()))
    opposite = concentration(pair.ravel(), np.ones(loss.sum()))
    return dict(n=len(rows), won=int(win.sum()), lost=int(loss.sum()), net=int(diff.sum()),
                one=int((~both).sum()), double=int(both.sum()), lower=float(hurt[:, 0].sum()),
                raised=float(hurt[:, 1].sum()), rollback=int(max(0., recovery.max())),
                item=item, key=key, query=query, pair=opposite,
                dominant=bool(max(item['share'], query['share']) >= .5))


def subsets(db, small):
    rows = db['ordinary']
    fold = db['block'][rows[:, 0]]
    out = {}
    if not small:
        out.update(all=rows, outside=rows[fold != 0])
    for i in ([3] if small else range(5)):
        m = fold == i
        out[str(i)] = rows[m]
    return out


def worst(db, rows, scores):
    ids = db['links'][db['group'][rows[:, 0]]]
    _, inv = np.unique(ids, return_inverse=True)
    a, b = rows.T
    now = (scores['effect'][a] > scores['effect'][b]).astype(int)
    change = now - (scores['live'][a] > scores['live'][b])
    count = np.bincount(inv, change)
    return rows[inv == count.argmin()]
