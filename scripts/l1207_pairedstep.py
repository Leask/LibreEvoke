"""Exactly reflected changes on the native FP16 query support."""

import numpy as np

from l1_encode import check
from l1202_crosscodes import unpack

ARMS = ('base', 'human', 'reverse', 'native')
CHUNK = 16


def transport(w, h, ids):
    """Maximize the source gap on a symmetric, integer, fixed-mass grid."""
    w = w.astype(float)
    check((w > 0.).all() and np.array_equal(w, w.astype('e')), 'FP16 origin')
    power = np.frexp(w)[1]
    unit = 2. ** max(-24, int(power.max()) - 11)
    room = np.minimum(.25 * w, np.exp2(power) - w)
    capacity = np.floor(room / unit).astype(int)
    ix = np.lexsort((ids, h))
    i, j = 0, len(w) - 1
    delta = np.zeros(len(w), dtype=int)
    while i < j and h[ix[i]] < h[ix[j]]:
        lo, hi = ix[i], ix[j]
        count = min(capacity[lo], capacity[hi])
        delta[lo] -= count
        delta[hi] += count
        capacity[lo] -= count
        capacity[hi] -= count
        i += int(capacity[lo] == 0)
        j -= int(capacity[hi] == 0)
    x = delta * unit
    check(x.sum() == 0. and (abs(x) <= room).all(), 'Movement')
    for v in (w - x, w + x):
        check(np.array_equal(v.astype('e'), v) and (v > 0.).all(), 'Rounding')
    return x


def score(w, h):
    return (w * h).sum(-1)


def ranks(m):
    win = (m > 0.).all(-1)
    return np.stack([win, win.astype(int) - (m < 0.).all(-1)], axis=-1)


def evaluate(data):
    ids, w, y = data['qi'], data['qw'].astype(float), data['orientation']
    n = len(y)
    check(y.shape == (n, 2) and (abs(y) == 1).all(), 'Signs')
    check(w.shape == ids.shape == (2 * n, 64) and (ids >= 0).all(), 'Width')
    unpack(ids, w)
    d = unpack(data['di'], data['dw'])
    check(d.shape[0] == 4 * n and np.diff(d.indptr).min() > 0, 'Documents')
    h = []
    for k in range(2):
        left = 4 * (np.arange(len(w)) // 2) + 2 * k
        dx = d[left[:, None], ids].toarray() - d[(left + 1)[:, None], ids].toarray()
        h.append(dx.astype(float))
    rows, store = [], {}
    for k, source in enumerate(h):
        side = np.tile([1, -1], n)
        step = np.stack([transport(*r) for r in zip(w, source, ids, strict=True)])
        step *= side[:, None]
        store['step' + str(k)] = step.astype('f')
        check(np.array_equal(store['step' + str(k)], step), 'Step storage')
        frozen = (score(w, source) * side).reshape(n, 2).sum(1)
        native = np.where(frozen >= 0., 1, -1)
        directions = dict(base=np.zeros(n), human=y[:, k], reverse=-y[:, k], native=native)
        result = dict(active=int((step != 0.).any(1).sum()), mass=float(abs(step).sum() / w.sum()),
                      disagree=int((native != y[:, k]).sum()), ties=int((frozen == 0.).sum()))
        for task, t in [('source', k), ('other', 1 - k)]:
            table = result[task] = {}
            for name, sign in directions.items():
                v = (w + step * np.repeat(sign, 2)[:, None]).astype('e').astype(float)
                m = (score(v, h[t]) * side).reshape(n, 2) * y[:, t, None]
                store[task + str(k) + '_' + name] = m
                table[name] = ranks(m).sum(0).tolist()
            if task == 'source':
                check((store['source' + str(k) + '_human'] >= store['source' + str(k) + '_base']).all(),
                      'Damaged a source margin')
        rows.append(result)
    means = {}
    for task in ('source', 'other'):
        means[task] = {k: np.mean([r[task][k] for r in rows], axis=0).tolist() for k in ARMS}
    other = means['other']
    ok = all((np.array(other['human']) > other[k]).all() for k in ('base', 'native', 'reverse'))
    return dict(n=n, rows=rows, means=means, passed=ok), store
