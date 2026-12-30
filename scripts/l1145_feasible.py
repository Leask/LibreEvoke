"""Exhaustive one-dimensional feasibility on frozen binary scores."""

from collections import defaultdict
from fractions import Fraction
from itertools import combinations
from math import lcm

import numpy as np

from l1_encode import check

NAMES = ('count', 'component', 'linked')


def integer_weights(groups, links):
    g, ix, size = np.unique(groups, return_inverse=True, return_counts=True)
    _, cluster, extent = np.unique(links[g], return_inverse=True, return_counts=True)
    yield [1] * len(ix), 1
    for divisor, n in ((size, len(g)), (size * extent[cluster], len(extent))):
        scale = lcm(*map(int, divisor))
        w = [scale // int(v) for v in divisor]
        col = [w[i] for i in ix]
        check(sum(col) == n * scale, 'Mass drift')
        yield col, n * scale


def measure(values, rows):
    a, b = values[rows[:, ::2]], values[rows[:, 1::2]]
    win = (a > b).all(1)
    net = win.astype(int) - (a < b).all(1)
    return win.tolist(), net.tolist()


def axes(groups, links, fold, dual, values, rows):
    observed = {k: measure(v, rows) for k, v in values.items()}
    targets = {k: [] for k in observed}
    cols = [[] for _ in range(len(rows))]
    labels, scales = [], []
    for scope, mask in [('all', fold >= 0), ('outside', fold != 0)]:
        for kind, select in [('dual', dual), ('agree', ~dual)]:
            keep = np.flatnonzero(mask & select)
            check(len(keep) > 0, 'Empty task')
            for label, (weights, unit) in zip(NAMES, integer_weights(groups[keep], links),
                                              strict=True):
                for stat in (['W', 'P'] if kind == 'dual' else ['W']):
                    index = int(stat == 'P')
                    j = len(labels)
                    labels.append('/'.join([scope, kind, stat, label]))
                    scales.append(unit)
                    for row, mass in zip(keep, weights, strict=True):
                        cols[row].append((j, index, mass))
                    for arm, record in observed.items():
                        targets[arm].append(sum(w * record[index][r]
                                                for w, r in zip(weights, keep, strict=True)))
    return labels, scales, cols, targets


def event_table(rows, soft, title, ratios):
    # A simultaneous crossing on both sides is one event for that row.
    events = defaultdict(list)
    signs = []
    for i, ((a, b, c, d), factor) in enumerate(zip(rows, ratios, strict=True)):
        sign, roots = [], {}
        for j, (u, v) in enumerate(((a, b), (c, d))):
            start = Fraction(float(soft[u])) - Fraction(float(soft[v]))
            slope = (Fraction(float(title[u])) - Fraction(float(title[v]))) * factor
            sign.append(int(start > 0) - int(start < 0))
            if slope:
                t = -start / slope
                if t >= 0:
                    roots.setdefault(t, {})[j] = 1 if slope > 0 else -1
        for t, updates in roots.items():
            events[t].append((i, updates))
        signs.append(sign)
    return signs, events


def outcome(sign):
    win = int(min(sign) > 0)
    return win, win - int(max(sign) < 0)


def sweep(rows, soft, title, ratios, cols, initial):
    signs, events = event_table(rows, soft, title, ratios)
    current = list(initial)

    def update(batch, tie):
        for i, changes in batch:
            before = outcome(signs[i])
            for side, direction in changes.items():
                signs[i][side] = 0 if tie else direction
            after = outcome(signs[i])
            if before != after:
                for j, ix, unit in cols[i]:
                    current[j] += (after[ix] - before[ix]) * unit

    events.setdefault(Fraction(0), [])
    for t, batch in sorted(events.items()):
        update(batch, True)
        yield t, True, tuple(current)
        update(batch, False)
        yield t, False, tuple(current)


def limits(labels, scales, targets, strong):
    rules = []
    for i, label in enumerate(labels):
        if '/dual/' in label:
            arms = ['soft', 'hard', 'lexical'] if strong else ['soft']
            rules.append(max(targets[k][i] for k in arms) + 1)
        else:
            arms = ['soft', 'lexical'] if strong else ['soft']
            rules.append(max(targets[k][i] for k in arms) - scales[i] // 10**12)
    return rules


def certificate(labels, failures):
    # A bit marks a region where a constraint passes. An empty AND is
    # an infeasibility witness. Search in increasing cardinality.
    passed = ~np.asarray(failures, dtype=bool)
    n = len(passed)
    bits = [int.from_bytes(np.packbits(column).tobytes(), 'big') for column in passed.T]

    def count(indices):
        common = bits[indices[0]]
        for j in indices[1:]:
            common &= bits[j]
        return common.bit_count()

    def subset(token):
        return count([i for i, label in enumerate(labels) if token in label])

    remain = count(list(range(len(bits))))
    conflict = []
    if not remain:
        for k in range(1, len(bits) + 1):
            hit = next((idx for idx in combinations(range(len(bits)), k) if not count(idx)), None)
            if hit is not None:
                conflict = [labels[i] for i in hit]
                break
    return dict(regions=n, feasible=remain, conflicts=conflict, dual=subset('/dual/'),
                agree=subset('/agree/'), full=subset('all/'), outside=subset('outside/'),
                points=int(passed[::2].all(1).sum()))


def diagnose(rows, groups, links, fold, dual, scores, ratios):
    labels, scales, cols, targets = axes(groups, links, fold, dual, scores, rows)
    cutoffs = {k: limits(labels, scales, targets, k == 'strong') for k in ('soft', 'strong')}
    out = {}
    for key in 'ab':
        buckets = {k: [] for k in cutoffs}
        path = sweep(rows, scores['soft'], scores['teacher'], ratios[key], cols, targets['soft'])
        last = None
        for t, point, record in path:
            if t < 1 or (t == 1 and point):
                last = record
            for name, lo in cutoffs.items():
                buckets[name].append([v < bound for v, bound in zip(record, lo, strict=True)])
        check(last == tuple(targets[key]), 'Mixture rounding changed ranks')
        out[key] = {k: certificate(labels, v) for k, v in buckets.items()}
    return out
