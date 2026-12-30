"""Fit posting counts by a single visit price, never using relevance labels."""

import numpy as np

from l2_cap import ceiling, prune, retain


def frontier(values, n):
    """All feasible retained counts, background errors and means."""
    v = np.sort(values.astype(float))
    if len(v) > n or not len(v) or not np.isfinite(v).all() or v.min() <= 0.:
        raise ValueError('Invalid column')
    ends = np.r_[0, np.flatnonzero(v[1:] != v[:-1]) + 1, len(v)][::-1]
    k = len(v) - ends
    sums = np.r_[0., np.cumsum(v)][ends]
    bias = sums / np.maximum(1, n - k)
    error = np.r_[0., np.cumsum(v * v)][ends] - sums * bias
    return k, np.maximum(error, 0.), bias


def solve(k, error, ptr, price_weight, freq, target):
    """Columns have a variable number of options in increasing k order."""
    if (not len(freq) or (freq <= 0).any() or not np.isfinite(price_weight).all()
            or not (price_weight > 0.).all() or target < 0
            or (np.diff(ptr) <= 0).any() or (k[ptr[:-1]] != 0).any()):
        raise ValueError('Bad dual inputs')
    loss = error * np.repeat(price_weight, np.diff(ptr))
    ids = np.arange(len(k), dtype=np.int32)
    starts = ptr[:-1]
    columns = np.repeat(np.arange(len(freq), dtype=np.int32), np.diff(ptr))

    def best(p):
        z = loss + p * k
        minima = np.minimum.reduceat(z, starts)
        j = np.minimum.reduceat(np.where(z == minima[columns], ids, len(k)), starts)
        return j, int(freq @ k[j])

    a = b = 0.
    j, spent = best(0.)
    if spent > target:
        b = float(loss.max()) + 1.
        for _ in range(96):
            mid = (a + b) / 2
            if mid == a or mid == b:
                break
            if best(mid)[1] > target:
                a = mid
            else:
                b = mid
        j, spent = best(b)
        if best(a)[1] <= target or np.nextafter(a, np.inf) != b:
            raise ValueError('Invalid price bracket')
    if spent > target:
        raise ValueError('Over budget')
    value = float(freq @ loss[j])
    return j, dict(price=b, spent=spent, slack=int(target - spent),
                   objective=value, lower=value - b * (target - spent))


def render(csc, counts, bias):
    out = csc.copy()
    for j in np.flatnonzero(counts < np.diff(out.indptr)):
        a, b = out.indptr[j:j + 2]
        v = out.data[a:b]
        v[~retain(v, int(counts[j]))] = 0.
    out.eliminate_zeros()
    if not np.array_equal(np.diff(out.indptr), counts):
        raise ValueError('Tie cut')
    x = out.data - np.repeat(bias, counts)
    out.data = x.astype(np.float16).astype(np.float32)
    if not np.isfinite(out.data).all() or not (out.data > 0.).all():
        raise ValueError('Rounding changed support')
    return out.tocsr()


def compress(q, d):
    freq = q.getnnz(axis=0).astype(np.int64)
    df = d.getnnz(axis=0).astype(np.int64)
    if (q.shape[1] != d.shape[1] or not q.has_canonical_format or q.format != 'csr'
            or not (q.data > 0.).all() or not np.isfinite(q.data).all()):
        raise ValueError('Bad query bank')
    limit = ceiling(df, freq)['cap']
    _, cap, background, _ = prune(d, limit)
    counts = cap.getnnz(axis=0).astype(np.int64)
    target = int(freq @ counts)
    if target <= 0:
        raise ValueError('Empty reference')
    used = np.flatnonzero((freq > 0) & (df > 0))
    m = np.bincount(q.indices, q.data.astype(float) ** 2, minlength=d.shape[1])[used] / freq[used]
    c = d.tocsc()
    options = [frontier(c.data[c.indptr[j]:c.indptr[j + 1]], c.shape[0]) for j in used]
    ptr = np.r_[0, np.cumsum([len(a) for a, _, _ in options])]
    k, error, means = (np.concatenate(group) for group in zip(*options, strict=True))
    del options
    rows = ptr[:-1] + np.add.reduceat((k < np.repeat(counts[used], np.diff(ptr))).astype(int), ptr[:-1])
    if not np.array_equal(k[rows], counts[used]) or not np.allclose(means[rows], background[used]):
        raise ValueError('Cap reconstruction')
    arms = dict(zero=d, Cap=cap)
    report = dict(Cap=dict(limit=limit, spent=target, diagonal=float((freq[used] * m) @ error[rows])))
    for name, weight in [('Equal', np.ones_like(m)), ('Sham', np.random.default_rng(21901).permutation(m)),
                         ('Energy', m)]:
        j, fit = solve(k, error, ptr, weight, freq[used], target)
        keep, bias = counts.copy(), background.copy()
        keep[used], bias[used] = k[j], means[j]
        arms[name] = render(c, keep, bias)
        report[name] = dict(**fit, diagonal=float((freq[used] * m) @ error[j]),
                            removed=int((keep[used] == 0).sum()), columns=len(used))
    if report['Energy']['lower'] > report['Cap']['diagonal'] + 1.e-7:
        raise ValueError('Inconsistent bound')
    return arms, report


def decide(markets):
    if set(markets) != {'jp', 'es'}:
        raise ValueError('Incomplete markets')
    checks = {}
    gains = {k: sum(r['diffs'][k]['ndcg']['mean'] for r in markets.values()) / 2
             for k in ('Cap', 'Equal', 'Sham')}
    for loc, report in markets.items():
        new, old, cap = [report['stats'][name] for name in ('Energy', 'zero', 'Cap')]
        diffs = report['diffs']
        budget = report['budget']
        checks[loc] = dict(
            matched=all(.99 <= fit['spent'] / budget['Cap']['spent'] <= 1. for fit in budget.values()),
            ranked=min(diffs['zero'][k]['ci'][0] for k in ('ndcg', 'strict')) >= -.002,
            exposure=diffs['zero']['known_e_100']['mean'] >= -.002,
            size=new['postings'] <= old['postings'] * .90,
            cost=max(new['work'][k] / old['work'][k] for k in ('mean', 'p95')) <= .60,
            reach=new['touched']['mean'] <= old['touched']['mean'] * .90,
            full=not new['empty'], gain=diffs['Cap']['ndcg']['mean'] > 0.,
            rms=new['rms'] < cap['rms'])
    return dict(checks=checks, gains=gains, advance=min(gains.values()) >= .001
                and all(all(v.values()) for v in checks.values()))
