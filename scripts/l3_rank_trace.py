"""Exact, descriptive rank accounting for the one-pass TRAIN readers."""

from math import fsum
from typing import NamedTuple

import numpy as np

from l3_graded import D, LIMIT
from l3_supply import require
from l3_train_pairs import METRICS, NAMES, SEEDS, bootstrap


CUT = 100
ABSENT = (-1, -1, -1, -1)
CENSORED = (CUT, -1)
COMPONENTS = ('coverage', 'judged', 'unjudged')
ARMS = ('protected:both-blind', 'protected:both-frozen', 'dense-both', 'dense-frozen')


class Item(NamedTuple):
    position: int
    grade: int
    counts: tuple  # judged ahead, judged tied, unjudged ahead, unjudged tied


def ranks(head, spill, observed, ids, grades, sparse):
    """Inputs already ordered and checked by the original scoring reader."""
    capacity = max(LIMIT, len(ids) + CUT)
    require(0 <= len(head) <= capacity and spill >= 0
            and (not spill or len(head) == capacity), 'Trace frontier')
    active = observed > 0 if sparse else np.ones(len(ids), dtype=bool)
    known = np.sort(observed[active])
    asc = head[::-1]

    def counts(value):
        lo = int(known.searchsorted(value))
        hi = int(known.searchsorted(value, side='right'))
        judged = len(known) - hi, hi - lo - 1
        if not len(asc) or value < asc[0]:
            require(len(head) == capacity, 'Missing rank')
            return judged + CENSORED
        a = int(asc.searchsorted(value))
        b = int(asc.searchsorted(value, side='right'))
        ahead = len(asc) - b - judged[0]
        tied = b - a + (spill if a == 0 else 0) - (hi - lo)
        require(b > a and min(ahead, tied) >= 0, 'Judged counts exceed rank')
        return judged + (CENSORED if ahead >= CUT else (ahead, tied))

    return tuple(
        Item(int(i), int(g), counts(s) if ok else ABSENT)
        for i, g, s, ok in zip(ids, grades, observed, active, strict=True)
    )


def fraction(judged, unjudged):
    """Mean slot discount and top-100 admission probability, before gains."""
    if unjudged == CENSORED:
        return 0., 0.
    start = judged[0] + unjudged[0]
    width = 1 + judged[1] + unjudged[1]
    return (fsum(D[start:start + width]) / width,
            min(width, max(0, CUT - start)) / width)


def compare(old, new, *, fixed):
    """Decompose new - old. Retain topic denominators, not only changed hits."""
    before, after = old['trace'], new['trace']
    require(len(before) == len(after) > 0, 'Trace size')
    labels = [x.grade for x in before]
    ideal = fsum(g * d for g, d in zip(sorted(labels, reverse=True), D))
    useful = sum(g >= 2 for g in labels)
    actual = np.zeros((2, 2))
    delta = np.zeros((3, 2))
    enters = leaves = 0
    for x, y in zip(before, after, strict=True):
        require(x[:2] == y[:2], 'Judgment alignment')
        weights = np.array([x.grade / (ideal or 1), int(x.grade >= 2) / (useful or 1)])

        def score(j, u):
            return weights * fraction(j[:2], u[2:])

        a, b = x.counts, y.counts
        first = score(a, a) if a != ABSENT else np.zeros(2)
        last = score(b, b) if b != ABSENT else np.zeros(2)
        actual += (first, last)
        if a == b:
            continue
        if ABSENT in (a, b):
            require(not fixed, 'Changed hybrid support')
            enters += int(a == ABSENT)
            leaves += int(b == ABSENT)
            delta[0] += last - first
        else:
            mixed = score(b, a) - score(a, b)
            delta[1] += .5 * (last - first + mixed)
            delta[2] += .5 * (last - first - mixed)
    target = np.array([[row[k] for k in METRICS] for row in (old, new)])
    require(np.max(abs(actual - target)) < 1e-11
            and np.max(abs(delta.sum(0) - (target[1] - target[0]))) < 1e-11,
            'Rank trace parity')
    return delta, enters, leaves


def topics(sparse, signed, panel):
    """Join private reader outputs to the already verified primary panel."""
    n = len(panel.topics)
    values = np.empty((n, len(ARMS), 3, 2))
    changed = np.zeros(2, dtype=np.int64)
    for i, (topic, (a, rows), (b, dense)) in enumerate(
            zip(panel.topics, sparse, signed, strict=True)):
        require(a == b == topic, 'Trace topic order')
        require(set(dense) == {'dense', 'dense_bm25'}
                and set(rows) == set(NAMES) - set(dense), 'Trace arm set')
        base = rows['frozen']
        identity = [x[:2] for x in base['trace']]
        support = [x.counts != ABSENT for x in base['trace']]
        channels = [[x.counts != ABSENT for x in rows[k]['trace']] for k in ('sae', 'bm25')]
        require(support == [s or l for s, l in zip(*channels, strict=True)], 'Channel union')
        for group in (rows, dense):
            for name, row in group.items():
                require([x[:2] for x in row['trace']] == identity, 'Judgment alignment')
                live = [x.counts != ABSENT for x in row['trace']]
                if name in dense:
                    require(all(live), 'Dense support')
                elif name not in ('sae', 'bm25'):
                    require(live == support, 'Changed hybrid support')
                original = panel.ledgers[name]
                require(original.topics[i] == topic and
                        np.array_equal(original.scores[i], [row[k] for k in METRICS]),
                        'Trace endpoint identity')
        teacher = dense['dense']
        reference, enters, leaves = compare(base, teacher, fixed=False)
        changed += (enters, leaves)
        runs = []
        for seed in SEEDS:
            both = rows[f'{seed}-1-both']
            blind = rows[f'{seed}-1-blind']
            a1 = compare(blind, both, fixed=True)[0]
            a2 = compare(base, both, fixed=True)[0]
            a3 = compare(both, teacher, fixed=False)[0]
            runs.append([a1, a2, a3, reference])
        values[i] = np.mean(runs, axis=0)
    return values, changed


def summary(values, roots, mask, primary):
    """Paired conditional intervals use the exact existing topic and draw order."""
    rows = values[mask]
    n = len(rows)
    require(rows.shape == (primary['topics'], len(ARMS), 3, 2)
            and len(values) == len(roots), 'Panel shape')
    draws, witness = bootstrap(roots[mask], rows.reshape(n, -1), primary['seed'])
    require(witness == primary['draws'], 'Draw order')
    bounds = np.quantile(draws, [.025, .975], axis=0).reshape(2, len(ARMS), 3, 2)
    means = rows.mean(0)
    result = {}
    for i, arm in enumerate(ARMS):
        result[arm] = {}
        for k, metric in enumerate(METRICS):
            net = float(means[i, :, k].sum())
            if i < 3:
                ref = arm if i < 2 else 'protected:both-dense'
                original = primary['differences'][ref][metric]['mean']
                expected = original if i < 2 else -original
            else:
                expected = (primary['means']['dense'][metric]
                            - primary['means']['frozen'][metric])
            require(abs(net - expected) < 1e-11, 'Paired net')
            result[arm][metric] = dict(
                net=net,
                parts={key: dict(mean=float(means[i, j, k]),
                                 interval=bounds[:, i, j, k].tolist())
                       for j, key in enumerate(COMPONENTS)},
            )
    return dict(topics=n, draws=witness, contrasts=result)
