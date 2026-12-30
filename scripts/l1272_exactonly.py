"""Does positive-only evidence from other families predict an ordering?"""

from collections import Counter, defaultdict

import numpy as np

from l1_encode import check
from l1202_crosscodes import unpack
from l1216_companions import transfer
from l1246_intervene import lists, metrics
from l1251_farvote import screen

METHODS = ('own', 'matched', 'mirror', 'raw', 'reflect', 'base', 'unadjusted')
ARMS = tuple(c + '_' + k for c in ('word', 'gram') for k in METHODS)
FIELDS = ('pair', 'head', 'repairs', 'losses')


def donors(groups):
    buckets = defaultdict(list)
    for i, g in enumerate(groups):
        if len(g) and (g == 3).all():
            buckets[len(g)].append(i)
    target = np.full(len(groups), -1, dtype=np.int32)
    for ids in buckets.values():
        if len(ids) > 1:
            target[ids] = ids[1:] + ids[:1]
    return target, sum(map(len, buckets.values()))


def actions(ids, w, means):
    raw = transfer(ids, w, w)[0]
    order = np.rint(means * 2 ** 32)
    moves = [transfer(ids, w, f)[0] if np.ptp(f) else raw for f in order]
    own, matched, plain = moves
    step = np.stack([own, matched, -own, raw, -raw, np.zeros_like(w), plain])
    check((abs(step).sum(1) == [abs(raw).sum()] * 5 + [0., abs(raw).sum()]).all(), 'Cost')
    check((abs(step) <= w * .25).all() and not step.sum(1).any(), 'Limits')
    after = w + step
    check((after > 0.).all() and np.array_equal(after, after.astype('e')), 'Grid')
    return step


def prepare(data, side):
    # This function sees only one half of the grade and document arrays.
    groups = np.split(data['grade'], data['length'].cumsum()[:-1])
    match, eligible = donors(groups)
    doc = unpack(data['di'], data['dw'])
    by_query = np.split(np.arange(len(data['grade'])), data['length'].cumsum()[:-1])
    total = np.asarray(doc.sum(axis=0)).ravel()
    support = np.flatnonzero(match >= 0)
    out = {}
    for i in support:
        j = match[i]
        ids = data['qi'][i]
        size = len(by_query[i])
        check(i != j and len(by_query[j]) == size and doc.shape[0] > 2 * size, 'Pool')
        pos, alt = [doc[by_query[k]][:, ids].toarray().sum(0) for k in (i, j)]
        ref = (total[ids] - pos - alt) / (doc.shape[0] - 2 * size)
        means = np.stack([pos / size - ref, alt / size - ref, pos / size])
        steps = actions(ids, data['qw'][i].astype(float), means)
        out[i, side] = (int(j), size, means, steps)
    return out, eligible


def partition(data, side):
    groups = np.split(np.arange(len(data['grade'])), data['length'].cumsum()[:-1])
    pieces = [g[side::2] for g in groups]
    ix = np.concatenate(pieces)
    return dict(qi=data['qi'], qw=data['qw'], length=np.array(list(map(len, pieces))),
                di=data['di'][ix], dw=data['dw'][ix], grade=data['grade'][ix])


def evaluate(data, mixture):
    eligible = 0
    frozen = {}
    for side in (0, 1):
        result, n = prepare(partition(data, side), side)
        frozen.update(result)
        eligible += n
    lex, scale, old = mixture
    rows, values, counts = [], [], []
    start = 0
    for i, (docs, g) in enumerate(lists(data)):
        end = start + len(g)
        for side in (0, 1):
            held = slice(1 - side, None, 2)
            y = g[held]
            if (i, side) not in frozen or np.ptp(y) == 0:
                continue
            j, size, _, steps = frozen[i, side]
            rows.append((i, side, j, size))
            sem = docs[held] @ (data['qw'][i].astype(float) + steps).T
            u, v = np.where(y[:, None] > y[None, :])
            measures, changes = [], []
            for k in (0, 1):
                s = sem + lex[start:end][held, k, None] * scale[side, k]
                m = metrics(s, y)
                check(np.allclose(m[[5, 3]], old[i, side, k, [1, 2]], rtol=0., atol=1.e-12), 'Reference')
                wins = s[u] > s[v]
                ref = wins[:, 5:6]
                changes.append(np.stack([(~ref & wins).sum(0), (ref & ~wins).sum(0)], axis=1))
                measures.append(m - m[5])
            values.append(measures)
            counts.append(changes)
        start = end
    check(len(set(r[0] for r in rows)) == len(rows), 'Repeated question')
    n = len(rows)
    diff = np.array(values, dtype=float).reshape(n, 2, len(METHODS), 2)
    flips = np.array(counts, dtype=np.int32).reshape(diff.shape)
    tests = [screen(m[:, :1] - m[:, 1:6]) for m in diff.transpose(1, 0, 2, 3)]
    delta = diff.sum(0).reshape(-1, 2) / max(n, 1)
    total = flips.sum(0).reshape(-1, 2)
    learned = {k: dict(zip(FIELDS, [*x.tolist(), *y.tolist()], strict=True))
               for k, x, y in zip(ARMS, delta, total, strict=True)}
    sizes = Counter(str(r[3]) for r in rows)
    equal = sum(np.ptp(g) == 0 for g in np.split(data['grade'], data['length'].cumsum()[:-1]))
    info = dict(learned=learned, tests=tests, eligible=eligible, matched=len(frozen), n=n, sizes=dict(sizes),
                equal=int(equal), passed=n >= 128 and all(t['passed'] for t in tests))
    order = sorted(frozen)
    keys = np.array([(i, s, *frozen[i, s][:2]) for i, s in order], dtype=np.int32).reshape(-1, 4)
    means = np.array([frozen[k][2] for k in order], dtype=float).reshape(-1, 3, 64)
    steps = np.array([frozen[k][3] for k in order], dtype=float).reshape(-1, len(METHODS), 64)
    return info, dict(keys=keys, means=means, steps=steps, values=diff, counts=flips,
                      rows=np.array(rows, dtype=np.int32).reshape(-1, 4))
