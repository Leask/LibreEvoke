"""Post-screen TRAIN diagnosis: useful ordering vs positions of useful slots."""

from itertools import groupby
from math import comb, fsum
from typing import NamedTuple

import numpy as np

from l3_graded import D
from l3_query_ledgers import restore
from l3_query_order import supplement
from l3_query_outcomes import analyze, trace_order
from l3_rank_trace import ABSENT, CENSORED, fraction
from l3_supply import require
from l3_train_pairs import SEEDS


CONTRASTS = ('both-blind', 'noise-blind', 'both-noise')
KEYS = ('order', 'positions', 'grade1', 'total', 'before_room', 'after_room')


class Profile(NamedTuple):
    support: tuple
    gain: tuple
    weight: tuple
    grade1: float
    room: float
    actual: float


def discounts(start, width, useful):
    """Expected discounts of successive useful slots in a uniform tie."""
    require(start >= 0 and 0 < useful <= width, 'Tie shape')
    result = [0.] * useful
    for i, d in enumerate(D[start:start + width]):
        # Exactly j useful rows among the first i, then one at offset i.
        # Choose at most nine items even in a corpus-sized tie.
        for j in range(max(0, i - (width - useful)), min(i + 1, useful)):
            num = comb(useful, j) * comb(width - useful, i - j) * (useful - j)
            den = comb(width, i) * (width - i)
            result[j] += d * (num / den)
    return result


def profile(row, truth):
    """Grade identities and occupied positions are independent within a tie."""
    items = row['trace']
    require(tuple(x[:2] for x in items) == truth and
            len({i for i, _ in truth}) == len(truth) and
            all(g in (0, 1, 2, 3) for _, g in truth), 'Slot judgments')
    trace_order(items, row['eligible'])
    live = [x for x in items if x.counts != ABSENT]
    support = (row['eligible'], truth, tuple(x.position for x in live))
    grades = sorted((g for _, g in truth), reverse=True)
    ideal = fsum(g * d for g, d in zip(grades, D)) or 1.
    gain, weight, weak = [], [], []
    for counts, members in groupby(sorted(live, key=lambda x: x.counts), lambda x: x.counts):
        block = [x.grade for x in members]
        weak.append(block.count(1) * fraction(counts[:2], counts[2:])[0])
        n = block.count(3) + block.count(2)
        if not n:
            continue
        gain.extend([2. + block.count(3) / n] * n)
        # Judged order is still known below 100 unjudged competitors.
        if counts[2:] == CENSORED:
            weight.extend([0.] * n)
        else:
            weight.extend(discounts(counts[0] + counts[2], 1 + counts[1] + counts[3], n))
    weight = tuple(d / ideal for d in weight)
    grade1 = fsum(weak) / ideal
    total = grade1 + fsum(g * d for g, d in zip(gain, weight, strict=True))
    best = sorted((x.grade for x in live if x.grade >= 2), reverse=True)
    room = fsum((b - g) * d for b, g, d in zip(best, gain, weight, strict=True))
    require(room >= -1.e-11 and abs(row['ndcg10'] - total) < 1.e-11, 'Slot readout')
    return Profile(support, tuple(gain), weight, grade1, max(0., room), row['ndcg10'])


def change(a, b):
    """Average the two orders of substitution. A descriptive identity only."""
    require(a.support == b.support, 'Changed support')
    rows = tuple(zip(a.gain, b.gain, a.weight, b.weight, strict=True))
    order = .5 * fsum((y - x) * (v + w) for x, y, v, w in rows)
    positions = .5 * fsum((y + x) * (w - v) for x, y, v, w in rows)
    weak = b.grade1 - a.grade1
    actual = b.actual - a.actual
    require(abs(fsum((order, positions, weak)) - actual) < 1.e-11, 'Slot components')
    return order, positions, weak, actual, a.room, b.room


def describe(group, sparse, primary, checks, guard):
    """Only after the existing paired gate and depth draw verification."""
    n = len(group.topics)
    require(group.role == 'depth' and n == primary['topics'] == checks['topics'] == 1249
            and checks['seeds'] == list(SEEDS) and checks['draws'] == primary['draws']
            and primary['seed'] == 34021, 'Depth draw')
    data = np.empty((n, len(SEEDS), len(CONTRASTS), len(KEYS)))
    for i, (q, labels, (a, left)) in enumerate(zip(group.topics, group.rows, sparse, strict=True)):
        if i % 128 == 0:
            guard()
        require(q == a, 'Topic order')
        truth = tuple(zip(*labels, strict=True))
        frozen = profile(left['frozen'], truth)
        for j, seed in enumerate(SEEDS):
            p = {k: profile(left[f'{seed}-1-{k}'], truth) for k in ('both', 'noise', 'blind')}
            require(all(x.support == frozen.support for x in p.values()), 'Frozen support')
            for k, label in enumerate(CONTRASTS):
                new, old = label.split('-')
                data[i, j, k] = change(p[old], p[new])
    guard()
    by_seed = data.mean(axis=0)
    result = {}
    for k, label in enumerate(CONTRASTS):
        values = {key: dict(mean=float(by_seed[:, k, t].mean()),
                            by_seed=by_seed[:, k, t].tolist())
                  for t, key in enumerate(KEYS)}
        if label.startswith('both-'):
            ref = primary['differences']['protected:' + label]['ndcg10']
            require(abs(ref['mean'] - values['total']['mean']) < 1.e-11, 'Primary mismatch')
        result[label] = values
    return dict(topics=n, seeds=list(SEEDS), draws=checks['draws'], contrasts=result)


def reduce_with_slots(plan, expected, study, columns, receipt, guard):
    """One authenticated restore. No scoring, selection or gate changes."""
    depth, general = restore(plan, expected, study, columns, receipt, guard)
    result = analyze(study, plan.grading, depth, general, guard)
    order = supplement(study.depth, depth, result['depth'], guard)
    slots = describe(study.depth, depth[0], result['depth'], order, guard)
    return result, order, slots
