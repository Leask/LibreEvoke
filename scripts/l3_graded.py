"""One-pass full-collection graded diagnostics, not L2's binary score.

Call with a query and the exact scores in verified corpus order, not
a shortlist. Always keep unjudged competitors. No grade is imputed.
"""

from functools import lru_cache
from math import comb, fsum, log2

import numpy as np

from l3_supply import require


LIMIT = 1000
D = tuple(1. / log2(i + 2) for i in range(10))


def frontier(blocks, n, ids, sparse):
    """Keep the first 1,000 scores and the rest of the last tie count.

    IDs are sorted, unique positions. The initial blocks may be entirely
    empty of eligible hits. A discarded score below today's cutoff can
    never return; a tie at today's cutoff matters until that cutoff rises.
    """
    head = np.empty(0, dtype=np.float64)
    observed = np.empty(len(ids), dtype=np.float64)
    extra = at = found = eligible = 0
    for start, values in blocks:
        v = np.asarray(values)
        require(type(start) is int and start == at and v.ndim == 1 and v.size
                and v.dtype.kind == 'f' and v.itemsize <= 8 and np.isfinite(v).all(), 'Score block')
        at += len(v)
        require(at <= n, 'Extra rows')
        end = int(ids.searchsorted(at))
        observed[found:end] = v[ids[found:end] - start]
        found = end
        if sparse:
            require(v.min() >= 0, 'Negative sparse score')
            v = v[v > 0]
        eligible += len(v)
        if not len(v):
            continue
        chunk = np.concatenate((head, v))
        if len(chunk) > LIMIT:
            chunk.partition(-LIMIT)
            last = chunk[-LIMIT]
            if len(head) < LIMIT or last != head[0]:
                extra = 0
            extra += int(np.count_nonzero(chunk[:-LIMIT] == last))
            head = chunk[-LIMIT:].copy()
        else:
            head = chunk
            # The next merge needs a known minimum when exactly full.
            if len(head) == LIMIT:
                head.partition(0)
    require(at == n and found == len(ids), 'Incomplete scores')
    return np.sort(head)[::-1], extra, observed, eligible


@lru_cache(maxsize=512)
def first_weights(start, size, useful):
    """Expected discounts of the ordered useful slots in a uniform tie."""
    return tuple(
        fsum(D[start + p] * comb(p, j) * comb(size - p - 1, useful - j - 1)
             for p in range(j, size - useful + j + 1)) / comb(size, useful)
        for j in range(useful)
    )


def membership(size, take, twos, threes):
    """Conditional law of counts in the selected prefix of a tie."""
    if take == size:
        yield twos + threes, threes, 1.
        return
    total = comb(size, take)
    rest = size - twos - threes
    for hi in range(min(threes, take) + 1):
        for lo in range(max(0, take - hi - rest), min(twos, take - hi) + 1):
            choices = comb(twos, lo) * comb(threes, hi) * comb(rest, take - hi - lo)
            yield lo + hi, hi, choices / total


def ordered_limits(ties, available, total):
    """Expected best grade-3 bonus at the observed useful slots.

    Only the last tie may be partially visible. Condition on its
    membership before taking any maxima; min(E[X], y) is not E[min(X,y)].
    """
    prior, seen = (), 0
    for start, size, take, twos, threes in ties:
        if size == take:
            prior += first_weights(start, size, twos + threes)
            seen += threes
            continue
        limits = np.zeros(3)
        for useful, selected, p in membership(size, take, twos, threes):
            slots = prior + first_weights(start, take, useful)
            limits += p * np.array([fsum(slots[:m]) for m in (seen + selected, available, total)])
        return limits
    return np.array([fsum(prior[:m]) for m in (seen, available, total)])


def readout(head, extra, observed, grades, sparse):
    accept = observed > 0. if sparse else np.ones(len(grades), dtype=bool)
    total = int((grades == 3).sum())
    available = int(((grades == 3) & accept).sum())
    useful = int((grades >= 2).sum())
    ideal = fsum(g * w for g, w in zip(sorted(map(int, grades), reverse=True), D))
    hits = {k: 0. for k in (50, 100, LIMIT)}
    weak = base = bonus = judged = rr = 0.
    ties = []
    # Process only groups with a judgment. All other groups still occupy
    # their full rank intervals, including the unobserved part of a tie.
    asc = head[::-1]
    for score in np.unique(observed[accept]):
        start = len(head) - int(asc.searchsorted(score, side='right'))
        if start == len(head):
            continue
        end = len(head) - int(asc.searchsorted(score))
        require(end > start, 'Missing score')
        size = end - start + (extra if end == len(head) else 0)
        g = grades[observed == score]
        require(len(g) <= size, 'Impossible group')
        two, three = int((g == 2).sum()), int((g == 3).sum())
        good = two + three
        for k in hits:
            hits[k] += good * min(size, max(0, k - start)) / size
        if start >= 10:
            continue
        take = min(size, 10 - start)
        rate = fsum(D[start:start + take]) / size
        judged += len(g) * take / size
        weak += int((g == 1).sum()) * rate
        base += good * rate
        bonus += three * rate
        ties.append((start, size, take, two, three))

    ties.sort()
    for start, size, take, two, three in ties:
        good = two + three
        if good:
            remaining = 1.
            for j in range(take):
                hit = remaining * good / (size - j)
                rr += hit / (start + j + 1)
                remaining -= hit
                if j >= size - good:
                    break
            break

    inside, active, full = ordered_limits(ties, available, total)
    require(-1.e-12 <= bonus <= inside + 1.e-12 and inside <= active + 1.e-12
            and active <= full + 1.e-12 and full <= base + 1.e-12, 'Invalid ceilings')
    z = ideal or 1.
    terms = dict(weak=weak / z, useful_slots=(2 * base + full) / z, within=(inside - bonus) / z,
                 outside=(active - inside) / z, absent=(full - active) / z)
    ndcg = (weak + 2 * base + bonus) / z
    rebuilt = terms['weak'] + terms['useful_slots'] - terms['within'] - terms['outside'] - terms['absent']
    require(abs(ndcg - rebuilt) < 1.e-12 and 0. <= ndcg <= 1. + 1.e-12, 'Decomposition')
    return dict(ndcg10=ndcg, binary10=base / (fsum(D[:useful]) or 1.), judged10=judged / 10,
                mrr10=rr, **{'recall' + str(k): x / (useful or 1) for k, x in hits.items()},
                no_useful=not useful, no_gain=not ideal, **terms)


def evaluate(blocks, n, ids, grades, *, sparse):
    """Use original grade 0..3 and zero-based corpus positions for one topic."""
    ids, grades = np.asarray(ids), np.asarray(grades)
    require(type(n) is int and n > 0 and type(sparse) is bool, 'Mode')
    require(ids.ndim == 1 and len(ids) and ids.dtype.kind in 'iu' and ids.min() >= 0
            and ids.max() < n and len(set(ids)) == len(ids), 'IDs')
    require(grades.shape == ids.shape and grades.dtype.kind in 'iu' and grades.min() >= 0 and grades.max() <= 3,
            'Grades')
    order = ids.argsort()
    head, extra, observed, eligible = frontier(blocks, n, ids[order].astype(np.intp), sparse)
    return dict(eligible=eligible, **readout(head, extra, observed, grades[order], sparse))
