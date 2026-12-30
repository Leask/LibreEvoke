"""Budgeted query masking with unlabeled document moments."""

from collections import Counter

import numpy as np
from scipy import sparse

from l2_budget import bag
from l2_exposure import bm25

METHODS = ('Gap', 'Impact', 'Rare')


def moments(d):
    if (not d.has_canonical_format or not np.isfinite(d.data).all() or d.shape[0] == 0
            or not (d.data > 0.).all()):
        raise ValueError('Noncanonical documents')
    df = d.getnnz(axis=0).astype(np.int64)
    x = d.astype(float)
    n = d.shape[0]
    avg = np.bincount(x.indices, weights=x.data, minlength=d.shape[1]) / n
    sq = np.bincount(x.indices, weights=np.square(x.data), minlength=d.shape[1]) / n
    return df, np.maximum(0., sq - avg ** 2)


def masked(q, df, variance, method):
    if (method not in METHODS or q.shape[1] != len(df) or df.shape != variance.shape
            or not q.has_canonical_format or not (q.data > 0.).all()
            or not np.isfinite(q.data).all() or (df < 0).any() or not np.isfinite(variance).all()):
        raise ValueError('Invalid selector')
    result = q.copy()
    result.data.fill(0.)
    for a, b in zip(q.indptr[:-1], q.indptr[1:], strict=True):
        cols = q.indices[a:b]
        prices = df[cols]
        budget = int(prices.sum()) // 2
        values = np.square(q.data[a:b].astype(float))
        if method == 'Gap':
            values *= variance[cols] / np.maximum(1, prices)
        elif method == 'Rare':
            values = -prices
        for j in np.lexsort((cols, -values)):
            if 0 < prices[j] <= budget:
                result.data[a + j] = q.data[a + j]
                budget -= prices[j]
    result.eliminate_zeros()
    return result


def lexical(qs, docs, loc):
    if loc == 'jp':
        return bm25(qs, docs)
    if loc != 'es':
        raise ValueError('Unexpected market')
    rows = [bag(doc, loc) for doc in docs]
    df = Counter(k for row in rows for k in row)
    vocab = {k: i for i, k in enumerate(sorted(df))}
    avg = max(1., sum(sum(row.values()) for row in rows) / len(rows))

    def matrix(items, query):
        indices, values, ptr = [], [], [0]
        for v in items:
            scale = 1.2 * (.25 + .75 * sum(v.values()) / avg)
            for t in sorted(v.keys() & vocab.keys()):
                indices.append(vocab[t])
                values.append(np.log((1. + len(rows)) / (.5 + df[t])) if query
                              else 2.2 * v[t] / (scale + v[t]))
            ptr.append(len(indices))
        return sparse.csr_matrix((values, indices, ptr), shape=(len(items), len(vocab)), dtype=float)
    return matrix([bag(q, loc) for q in qs], True), matrix(rows, False)


def decide(markets):
    if set(markets) != {'jp', 'es'}:
        raise ValueError('Incomplete markets')
    checks = {}
    for loc, report in markets.items():
        gap, base = [report['stats'][name] for name in ('Gap', 'zero')]
        diffs = report['diffs']
        checks[loc] = dict(
            ranked=min(diffs['zero'][k]['ci'][0] for k in ('ndcg', 'strict')) >= -.002,
            exposure=diffs['zero']['known_e_100']['mean'] >= -.002,
            cost=max(gap['work'][k] / base['work'][k] for k in ('mean', 'p95')) <= .55,
            reach=gap['touched']['mean'] <= base['touched']['mean'] * .90,
            full=not gap['empty'] and gap['fill'] >= .95,
            controls=min(diffs[k]['ndcg']['mean'] for k in ('Impact', 'Rare')) > 0.)
    gain = sum(r['diffs']['Impact']['ndcg']['mean'] for r in markets.values()) / len(markets)
    advance = bool(gain >= .001 and all(all(v.values()) for v in checks.values()))
    return dict(checks=checks, gain=gain, advance=advance)
