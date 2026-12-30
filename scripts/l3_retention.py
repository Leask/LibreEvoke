"""Optional TRAIN ledger diagnostic. No access to models or score producers."""

from fractions import Fraction
from math import comb, fsum

import numpy as np

from l3_graded import D
from l3_query_ledgers import restore
from l3_query_outcomes import analyze, trace_order
from l3_rank_trace import ABSENT, CENSORED, CUT, fraction
from l3_supply import require
from l3_train_pairs import SEEDS, bootstrap


PAIRS = {
    'frozen-sae': ('sae', 'frozen'),
    'dense_bm25-dense': ('dense', 'dense_bm25'),
    'protected:both-blind': ('{}-1-blind', '{}-1-both'),
    'protected:both-frozen': ('frozen', '{}-1-both'),
    'dense-both': ('{}-1-both', 'dense'),
    'dense-frozen': ('frozen', 'dense'),
}
STATES = ('absent', 'below', 'partial', 'full')
FIELDS = (
    'old', 'new', 'net', 'shared_lo', 'shared_hi', 'gain_lo', 'gain_hi',
    'loss_lo', 'loss_hi', 'hidden_lo', 'hidden_hi', 'flat', 'flat_certain',
    'flat_possible', 'ndcg_net',
    *(f'{sign}_{state}' for sign in ('up', 'down') for state in STATES),
)


def _tails(h, n, m):
    """Exact P(X >= i) numerators for h shared items among m of n seats."""
    require(0 < h <= n and 0 < m < n and m <= CUT, 'Boundary size')
    totals = {}
    count = 0
    for i in range(min(m, h), 0, -1):
        count += comb(h, i) * comb(n - h, m - i)
        totals[i] = count
    return totals, comb(n, m)


def overlap(h, left, right):
    """Sharp expected intersection of useful common boundary members."""
    a, na = _tails(h, *left)
    b, nb = _tails(h, *right)
    # Opposite quantiles minimize (X+Y-h)+. Aligned ones maximize min(X,Y).
    lo = sum(max(0, x * nb + b.get(h + 1 - i, 0) * na - na * nb)
             for i, x in a.items())
    hi = sum(min(x * nb, b.get(i, 0) * na) for i, x in a.items())
    return Fraction(lo, na * nb), Fraction(hi, na * nb)


def _credit(item, ideal):
    c = item.counts
    if c == ABSENT or c[2:] == CENSORED:
        return Fraction(), None, 'absent' if c == ABSENT else 'below', 0.
    width = 1 + c[1] + c[3]
    seats = min(width, max(0, CUT - c[0] - c[2]))
    # Preserve the actual population, not the reduced fraction's denominator.
    boundary = (width, seats) if 0 < seats < width else None
    state = 'partial' if boundary else ('full' if seats else 'below')
    dcg = item.grade * fraction(c[:2], c[2:])[0] / (ideal or 1)
    return Fraction(seats, width), boundary, state, dcg


def compare(old, new):
    """One ordered contrast. Only the two marginal tie laws are specified."""
    labels = [x[:2] for x in old['trace']]
    require(labels and labels == [x[:2] for x in new['trace']] and
            len({i for i, _ in labels}) == len(labels) and
            all(i >= 0 and 0 <= g <= 3 for i, g in labels), 'Ordinal alignment')
    grades = [g for _, g in labels]
    ideal = fsum(g * w for g, w in zip(sorted(grades, reverse=True), D))
    useful = sum(g >= 2 for g in grades)
    denom = useful or 1

    def read(row):
        trace_order(row['trace'], row['eligible'])
        items = [_credit(x, ideal) for x in row['trace']]
        mass = sum((x[0] for x, g in zip(items, grades) if g >= 2), Fraction())
        require(abs(mass / denom - row['recall100']) < 1e-11 and
                abs(fsum(x[3] for x in items) - row['ndcg10']) < 1e-11,
                'Endpoint parity')
        return items, mass / denom

    before, a = read(old)
    after, b = read(new)
    fixed = Fraction()
    partial = []
    changes = {f'{s}_{k}': 0. for s in ('up', 'down') for k in STATES}
    for g, x, y in zip(grades, before, after, strict=True):
        diff = y[3] - x[3]
        if diff > 0:
            changes['up_' + x[2]] += diff
        elif diff < 0:
            changes['down_' + y[2]] -= diff
        if g >= 2:
            if x[1] and y[1]:
                partial.append((x[1], y[1]))
            else:
                fixed += min(x[0], y[0])
    low = high = Fraction()
    if partial:
        require(len(set(partial)) == 1, 'Multiple boundary blocks')
        low, high = overlap(len(partial), *partial[0])
    lo, hi = (fixed + low) / denom, (fixed + high) / denom
    require(max(0, a + b - 1) <= lo <= hi <= min(a, b), 'Impossible overlap')
    flat = useful > 0 and a == b
    ndcg = new['ndcg10'] - old['ndcg10']
    require(abs(fsum(changes['up_' + k] - changes['down_' + k] for k in STATES)
                - ndcg) < 1e-11, 'Graded partition')
    return dict(old=a, new=b, net=b - a, shared_lo=lo, shared_hi=hi,
                gain_lo=b - hi, gain_hi=b - lo, loss_lo=a - hi, loss_hi=a - lo,
                hidden_lo=min(a, b) - hi, hidden_hi=min(a, b) - lo,
                flat=flat, flat_certain=flat and hi < a, flat_possible=flat and lo < a,
                ndcg_net=ndcg, **changes)


def _pairs(arms):
    for (old, new) in PAIRS.values():
        seeds = SEEDS if '{}' in old + new else (None,)
        rows = [compare(arms[old.format(s)], arms[new.format(s)]) for s in seeds]
        yield [fsum(row[k] for row in rows) / len(rows) for k in FIELDS]


def _summary(roots, values, entry):
    n = len(roots)
    require(n == entry['topics'] and values.shape == (n, len(PAIRS), len(FIELDS)),
            'Role size')
    draws, pin = bootstrap(roots, values.reshape(n, -1), entry['seed'])
    require(pin == entry['draws'], 'Draw order')
    intervals = np.quantile(draws, [.025, .975], axis=0).reshape(2, *values.shape[1:])
    means = np.array([fsum(col) / n for col in values.reshape(n, -1).T])
    means = means.reshape(values.shape[1:])
    # Every weighted average of a constant column has the original value.
    fixed = (values == values[0]).all(axis=0)
    means[fixed] = values[0][fixed]
    intervals[:, fixed] = values[0][fixed]
    result = {}
    for i, (name, (old, new)) in enumerate(PAIRS.items()):
        block = {k: dict(mean=float(means[i, j]), interval=intervals[:, i, j].tolist())
                 for j, k in enumerate(FIELDS)}
        for k, metric in [('net', 'recall100'), ('ndcg_net', 'ndcg10')]:
            ref = entry['means']
            delta = fsum(ref[new.format(s)][metric] - ref[old.format(s)][metric]
                         for s in SEEDS) / len(SEEDS)
            require(abs(block[k]['mean'] - delta) < 1e-11, 'Paired net')
        result[name] = block
    return dict(topics=n, draws=pin, contrasts=result)


def review(plan, expected, study, columns, receipt, guard):
    """Use externally pinned ledgers only after original 47-arm acceptance."""
    runs = restore(plan, expected, study, columns, receipt, guard)
    primary = analyze(study, plan.grading, *runs, guard)
    result = {}
    for group, (sparse, signed) in zip(study[1:], runs, strict=True):
        roots = np.asarray(group.roots)
        values = np.empty((len(roots), len(PAIRS), len(FIELDS)))
        for i, ((_, a), (_, b)) in enumerate(zip(sparse, signed, strict=True)):
            if i % 64 == 0:
                guard()
            values[i] = list(_pairs(a | b))
        role = group.role
        result[role] = _summary(roots, values, primary[role])
        if role == 'general':
            labels, counts = np.unique(roots, return_counts=True)
            keep = roots != labels[counts.argmax()]
            key = 'without_largest'
            result[key] = _summary(roots[keep], values[keep], primary[key])
    guard()
    return primary, result
