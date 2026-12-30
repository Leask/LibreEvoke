"""Descriptive grade-3 vs grade-2 transfer from authenticated TRAIN rank traces."""

import numpy as np

from l3_query_ledgers import restore
from l3_query_outcomes import analyze, trace_order
from l3_supply import require
from l3_train_pairs import SEEDS, bootstrap


ARMS = ('both-blind', 'noise-blind', 'both-noise', 'dense-both')
FIELDS = ('net', 'moved', 'gains', 'harms')


def order(trace, truth, eligible=None):
    """Use the same joint rank check as the paired readout."""
    for item, pair in zip(trace, truth, strict=True):
        require(item[:2] == pair, 'Order identity')
    return np.asarray(trace_order(trace, eligible), dtype=np.int64)


def movement(before, after, high, low):
    """Sum half-credits before aggregating across pairs, topics or seeds."""
    gain = harm = 0
    for i in high:
        change = np.sign(after[low] - after[i]) - np.sign(before[low] - before[i])
        gain += int(change[change > 0].sum())
        harm -= int(change[change < 0].sum())
    return np.asarray([gain - harm, gain + harm, gain, harm], dtype=float) * .5


def topic(sparse, dense, judgments):
    ids, grades = judgments
    truth = tuple(zip(ids, grades, strict=True))
    require(len(set(ids)) == len(ids), 'Duplicate position')
    def checked(row):
        return order(row['trace'], truth, row['eligible'])

    live = checked(sparse['frozen']) >= 0
    teacher = checked(dense['dense'])
    require((teacher >= 0).all(), 'Incomplete dense order')
    high, low = (np.flatnonzero(np.asarray(grades) == g) for g in (3, 2))
    total = len(high) * len(low)
    require(total > 0, 'No graded pair')
    high, low = high[live[high]], low[live[low]]
    values = []
    for seed in SEEDS:
        both, blind, noise = (
            checked(sparse[f'{seed}-1-{arm}'])
            for arm in ('both', 'blind', 'noise')
        )
        require(all(np.array_equal(r >= 0, live) for r in (both, blind, noise)),
                'Changed support')
        rows = np.stack([movement(a, b, high, low) for a, b in (
            (blind, both), (blind, noise), (noise, both), (both, teacher))])
        require(rows[0, 0] - rows[1, 0] == rows[2, 0], 'Crossing sum')
        values.append(rows / total)
    return total, len(high) * len(low), np.stack(values)


def supplement(group, runs, primary, guard):
    n = len(group.topics)
    require(group.role == 'depth' and n == primary['topics'] == len(set(group.roots)) == 1249
            and len(group.roots) == len(set(group.topics)) == n
            and primary['seed'] == 34021, 'Depth only')
    totals = np.empty(n, dtype=np.int64)
    live = np.empty_like(totals)
    data = np.empty((n, len(SEEDS), len(ARMS), len(FIELDS)))
    sparse, signed = runs
    for i, (q, labels, (a, left), (b, right)) in enumerate(
            zip(group.topics, group.rows, sparse, signed, strict=True)):
        if i % 128 == 0:
            guard()
        require(q == a == b, 'Topic order')
        totals[i], live[i], data[i] = topic(left, right, labels)
    guard()
    paired = data.mean(axis=1)
    draws, pin = bootstrap(np.asarray(group.roots), paired.reshape(n, -1), primary['seed'])
    require(pin == primary['draws'], 'Root draw identity')
    limits = np.quantile(draws, [.025, .975], axis=0).reshape(2, len(ARMS), len(FIELDS))
    by_seed = data.mean(axis=0)
    means = paired.mean(axis=0)
    contrasts = {}
    for i, name in enumerate(ARMS):
        contrasts[name] = {
            k: dict(mean=float(means[i, j]), interval=limits[:, i, j].tolist(),
                    by_seed=by_seed[:, i, j].tolist())
            for j, k in enumerate(FIELDS)
        }
    guard()
    return dict(topics=n, draws=pin, seeds=list(SEEDS), pairs=int(totals.sum()),
                unavailable=int((totals - live).sum()), no_support=int((live == 0).sum()),
                mean_available=float((live / totals).mean()), contrasts=contrasts)


def reduce_with_order(plan, expected, study, columns, receipt, guard):
    """One restore and original decision. The second return cannot alter the gate."""
    depth, general = restore(plan, expected, study, columns, receipt, guard)
    primary = analyze(study, plan.grading, depth, general, guard)
    return primary, supplement(study.depth, depth, primary['depth'], guard)
