"""Fit nonnegative fusion using only one parity of source products."""

from collections import defaultdict
from fractions import Fraction
import math

import numpy as np

from l1_encode import check
from l1246_intervene import lists, metrics
from l1251_farvote import screen
from l1264_lexreplay import CHANNELS, FIELDS, PILOT

METHODS = ('local', 'base', 'shared', 'rotate', 'human')
ARMS = tuple(c + '_' + m for c in CHANNELS for m in METHODS)


def crossings(g, s, l):
    i, j = np.where(g[:, None] > g[None, :])
    a, b = s[i] - s[j], l[i] - l[j]
    points = []
    for k in np.flatnonzero(a * b < 0.):
        ratio = -Fraction(float(a[k])) / Fraction(float(b[k]))
        points.append((ratio, 1 if b[k] > 0. else -1))
    return max(1, len(i)), points


def optimal(samples, ref):
    check(np.isfinite(ref) and ref > 0., 'Reference')
    common = math.lcm(*(int(n) for n, _ in samples))
    events = defaultdict(int)
    at_ref = 0
    for n, points in samples:
        w = common // int(n)
        for x, sign in points:
            events[x] += w * sign
            if x < ref or (x == ref and sign < 0):
                at_ref += w * sign
    if not events:
        return ref
    keys = sorted(events)
    heights = [0]
    for x in keys:
        heights.append(heights[-1] + events[x])
    top = max(heights)
    if top == at_ref:
        return ref
    check(top > at_ref, 'Source maximum')
    candidates = []
    for i, height in enumerate(heights):
        if height == top:
            left = float(keys[i - 1]) if i else 0.
            right = float(keys[i]) if i < len(keys) else math.inf
            center = right / 2. if not i else left * 2. if math.isinf(right) else math.sqrt(left * right)
            check(left < center < right, 'Representable center')
            candidates.append(center)
    return min(candidates, key=lambda v: (abs(math.log(v / ref)), v))


def allocate(samples, base):
    pooled = optimal(samples, base)
    local = np.array([optimal([v], pooled) for v in samples])
    counts = np.array([len(v) for _, v in samples], dtype='i4')
    wrong = local.copy()
    for size in np.unique(counts):
        group = np.flatnonzero(counts == size)
        wrong[group] = np.roll(local[group], len(group) // 2)
    scale = np.column_stack([local, np.full(len(local), base), np.full(len(local), pooled), wrong])
    return scale, counts


def evaluate(data, lex, scale, previous, oracle):
    rows = []
    start = 0
    for r, (docs, g) in enumerate(lists(data)):
        end = start + len(g)
        rows.append((g, docs @ data['qw'][r].astype(float), lex[start:end]))
        start = end
    check(start == len(lex), 'Title coverage')
    n = len(rows)
    values = np.zeros((n, 2, 2, 5, 2))
    choices = np.empty((n, 2, 2, 4))
    supply = np.empty((n, 2, 2), dtype='i4')
    for side in range(2):
        for k in range(2):
            source = [crossings(g[side::2], s[side::2], l[side::2, k]) for g, s, l in rows]
            coefs, count = allocate(source, scale[side, k])
            choices[:, side, k] = coefs
            supply[:, side, k] = count
            for r, (g, s, l) in enumerate(rows):
                score = s[:, None] + l[:, k, None] * coefs[r]
                i, j = np.where(g[side::2, None] > g[None, side::2])
                z = score[side::2, 0]
                check((z[i] > z[j]).sum() == oracle[r, 1 - side, k, 0], 'Local ceiling')
                test = slice(1 - side, None, 2)
                values[r, side, k, :4] = metrics(score[test], g[test])
    check(np.allclose(values[:, :, :, 1], previous[:, :, :, 1], atol=1.e-12, rtol=0.), 'Original')
    values[:, :, :, 4] = previous[:, :, :, 0]
    diff = (values - values[:, :, :, 1:2]).mean(1)
    learned = {k: dict(zip(FIELDS, a.tolist(), strict=True))
               for k, a in zip(ARMS, diff.mean(0).reshape(-1, 2), strict=True)}
    cells = diff.transpose(1, 0, 2, 3)
    tests = [screen(x[:, :1] - x[:, 1:4]) for x in cells]
    shared = [screen(x[:, 2:3]) for x in cells]
    changed = (choices[:, :, :, :1] != choices).sum((0, 1))
    stats = dict(learned=learned, tests=tests, shared=shared, pooled=choices[0, :, :, 2].tolist(),
                 changed=changed.tolist(), evidence=(supply > 0).sum((0, 1)).tolist(),
                 passed=all(t['passed'] for t in tests))
    return stats, dict(values=values, choices=choices, supply=supply, oracle=oracle,
                       sem=np.concatenate([v[1] for v in rows]))
