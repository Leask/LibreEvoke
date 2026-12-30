"""Strict reversal opportunities by lexical contrast availability."""

import numpy as np

from l1_encode import check
from l127_router import match
from l1169_slotbounds import capacity, guards, inward, lookup
from l1170_slotpack import edit, pack, plans, tally

TYPES = ('both_zero', 'cross_zero', 'raw_zero', 'neither_zero')
FIELDS = ('rows', 'links', 'degenerate', 'calibrated_zero', 'bm_w', 'bm_p',
          'w', 'p', 'reachable', 'reach_links', 'moves', 'gain', 'net', 'gain_links')


def classes(x):
    check(np.isfinite(x).all() and (x >= 0.).all(), 'Negative or invalid score')
    a, b, d, c = x.astype(float).T
    raw = np.abs((a - b) + (d - c)) <= 1.e-12 * (a + b + d + c)
    cross = np.abs(a * d - b * c) <= 1.e-12 * (a * d + b * c)
    return (~raw).astype(int) + 2 * (~cross).astype(int)


def result(x):
    gap = x[:, ::2] - x[:, 1::2]
    w = (gap > 0.).all(1).astype(int)
    return w, w - (gap < 0.).all(1)


def restore(doc, ids, action):
    active = action != 0
    items = ids[active]
    cols = np.abs(action[active]).astype(int) - 1
    s = np.sign(action[active])
    available = np.zeros(doc.shape[0], bool)
    available[ids[~active]] = True
    if not len(items):
        return doc, available
    old = np.asarray(doc[items, cols]).ravel().astype(float)
    step = s * inward(old, np.inf, s)
    return edit(doc, list(zip(items, cols, s, step))), available


def study(keys, q, doc, use, tasks, links, bm, lex, base, actions):
    rows = tasks['dual']
    check(np.array_equal(keys[rows[:, :2], 1], keys[rows[:, 2:][:, ::-1], 1]), 'Crossing')
    ids = np.unique(keys[use, 1])
    mat, idle = restore(doc, ids, actions)
    check(np.array_equal(base[use], lex[use] + match(q, mat, keys[use])), 'Incumbent drift')
    view = lookup(q, mat, keys, ~use)
    cap = capacity(view, guards(tasks, base))
    candidates = plans(keys, rows, base, view, cap)['fixed']
    candidates = [e for e in candidates if idle[e[0][0]]]
    group = links[rows[:, 0]]
    kind = classes(bm[rows])
    w, p = result(base[rows])
    b, bp = result(bm[rows])
    a, b0, d, c = (bm[rows] == 0.).T
    deg = (a | d) & (b0 | c)
    calibrated = classes(lex[rows]) == 0
    out = {}
    for j, name in enumerate(TYPES):
        take = kind == j
        entries = [e for e in candidates if take[e[2]]]
        alone = np.unique(np.array([e[2] for e in entries], dtype=int))
        moves, cert = pack(entries)
        after = base.copy()
        if moves:
            after[use] = lex[use] + match(q, edit(mat, moves), keys[use])
        safety = tally(tasks, base, after, cert)
        check(not safety['broken'], 'Previous win lost')
        new, net = result(after[rows])
        gained = take & (new > w)
        counts = (take.sum(), len(np.unique(group[take])), deg[take].sum(), calibrated[take].sum(),
                  b[take].sum(), bp[take].sum(), w[take].sum(), p[take].sum(), len(alone),
                  len(np.unique(group[alone])), len(moves), gained.sum(), (net - p)[take].sum(),
                  len(np.unique(group[gained])))
        out[name] = dict(zip(FIELDS, map(int, counts), strict=True))
    return out
