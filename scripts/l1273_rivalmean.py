"""Isolate the competitor term on the same positive products."""

from collections import defaultdict

import numpy as np

from l1_encode import check
from l1202_crosscodes import unpack
from l1216_companions import transfer
from l1246_intervene import lists, metrics
from l1250_influence import choose
from l1251_farvote import screen
from l1272_exactonly import FIELDS, partition

METHODS = ('rival', 'donor', 'positive', 'shuffle', 'mirror', 'raw', 'reflect', 'base', 'human')
ARMS = tuple(c + '_' + m for c in ('word', 'gram') for m in METHODS)
SEED = 127301


def groups(grades):
    pools = defaultdict(list)
    for i, g in enumerate(grades):
        if (g == 3).any() and (g != 3).any():
            pools[tuple(np.bincount(g, minlength=4)[:3])].append(i)
    return list(pools.values())


def human(docs, g):
    i, j = np.where(g[:, None] > g[None, :])
    z = docs[i] - docs[j]
    z -= z.mean(1, keepdims=True)
    norm = np.linalg.norm(z, axis=1, keepdims=True)
    return (z / np.where(norm > 0., norm, 1.)).mean(0)


def directions(d, g, background, i, side):
    pos = d[g == 3].mean(0)
    rival = d[g != 3].mean(0)
    rng = np.random.default_rng([SEED, i, side])
    mask = rng.permutation(g) == 3
    shuffled = d[mask].mean(0) - d[~mask].mean(0)
    return np.stack([pos - rival, pos - background, pos, shuffled, human(d, g)])


def allocate(ids, w, f):
    raw = transfer(ids, w, w)[0]
    levels = np.rint(f[:4] * 2 ** 32)
    trials = [transfer(ids, w, x)[0] if np.ptp(x) else raw for x in levels]
    delta = np.stack([*trials, -trials[0], raw, -raw, np.zeros_like(raw), choose(ids, w, raw, f[4])])
    cost = abs(delta).sum(1)
    check((cost[np.arange(len(cost)) != 7] == abs(raw).sum()).all(), 'Equal budget')
    check((abs(delta) <= .25 * w).all() and not delta.sum(1).any(), 'Limits')
    after = w + delta
    check((after > 0.).all() and np.array_equal(after, after.astype('e')), 'Positive FP16')
    return delta


def prepare(data, side):
    bounds = data['length'].cumsum()[:-1]
    grades = np.split(data['grade'], bounds)
    rows = np.split(np.arange(len(data['grade'])), bounds)
    doc = unpack(data['di'], data['dw'])
    pools = groups(grades)
    result = {}
    for pool in pools:
        if len(pool) < 2:
            continue
        # Sum then subtract one's own total, keeping the other lists equally weighted.
        other = np.concatenate([rows[i][grades[i] != 3] for i in pool])
        total = np.asarray(doc[other].sum(0)).ravel()
        for i in pool:
            ids, g = data['qi'][i], grades[i]
            d = doc[rows[i]][:, ids].toarray()
            competitors = d[g != 3]
            denominator = len(competitors) * (len(pool) - 1)
            check(denominator == len(other) - len(competitors), 'Grade histogram')
            background = (total[ids] - competitors.sum(0)) / denominator
            f = directions(d, g, background, i, side)
            step = allocate(ids, data['qw'][i].astype(float), f)
            result[i, side] = (len(pool), f, step)
    return result, sum(map(len, pools))


def average(rows, diff):
    q, group = np.unique(rows[:, 0], return_inverse=True)
    size = np.bincount(group, minlength=len(q))
    check((size <= 2).all(), 'Halves')
    values = np.zeros((len(q), *diff.shape[1:]))
    np.add.at(values, group, diff)
    return q, values / size[:, None, None, None]


def evaluate(data, mixture):
    eligible, frozen = 0, {}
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
            pool, _, steps = frozen[i, side]
            rows.append((i, side, pool))
            sem = docs[held] @ (data['qw'][i].astype(float) + steps).T
            u, v = np.where(y[:, None] > y[None, :])
            measures, changes = [], []
            for k in (0, 1):
                s = sem + lex[start:end][held, k, None] * scale[side, k]
                m = metrics(s, y)
                check(np.allclose(m[[8, 7, 5]], old[i, side, k, :3], rtol=0., atol=1.e-12), 'Replay')
                wins = s[u] > s[v]
                ref = wins[:, 7:8]
                changes.append(np.stack([(~ref & wins).sum(0), (ref & ~wins).sum(0)], axis=1))
                measures.append(m - m[7])
            values.append(measures)
            counts.append(changes)
        start = end
    shape = (len(rows), 2, len(METHODS), 2)
    rows = np.array(rows, dtype=np.int32).reshape(-1, 3)
    diff = np.array(values, dtype=float).reshape(shape)
    flips = np.array(counts, dtype=np.int32).reshape(shape)
    questions, means = average(rows, diff)
    cells = means.transpose(1, 0, 2, 3)
    tests = [screen(m[:, :1] - m[:, 1:8]) for m in cells]
    reference = [screen(m[:, :1] - m[:, 8:]) for m in cells]
    n = len(questions)
    delta = means.sum(0).reshape(-1, 2) / max(n, 1)
    total = flips.sum(0).reshape(-1, 2)
    learned = {k: dict(zip(FIELDS, [*x.tolist(), *y.tolist()], strict=True))
               for k, x, y in zip(ARMS, delta, total, strict=True)}
    info = dict(learned=learned, tests=tests, reference=reference, eligible=eligible, matched=len(frozen),
                n=n, directions=len(rows), passed=n >= 128 and all(t['passed'] for t in tests))
    order = sorted(frozen)
    keys = np.array([(i, s, frozen[i, s][0]) for i, s in order], dtype=np.int32).reshape(-1, 3)
    axes = np.array([frozen[k][1] for k in order], dtype=float).reshape(-1, 5, 64)
    steps = np.array([frozen[k][2] for k in order], dtype=float).reshape(-1, len(METHODS), 64)
    return info, dict(keys=keys, axes=axes, steps=steps, values=diff, counts=flips, rows=rows)
