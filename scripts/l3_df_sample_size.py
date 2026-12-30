"""Explain the inclusion probabilities of the thread control, no new samples."""

from pathlib import Path

import numpy as np

from l3_df_sample import Groups, p95, require
from l3_df_sample_run import CODES, DATA, N, blocks, manifest, parent


PIN = 'e7ce9d5794691451abc9b07f0d2c3b68bc168cc5c82e0c61ffe77c1e2a4297ab'


def marginal(sizes, target):
    """Per-row marginal by thread. Requests are served largest first."""
    require(sizes.ndim == target.ndim == 1 and sizes.dtype.kind == target.dtype.kind == 'i'
            and sizes.min() > 0 and target.min() > 0, 'Sizes')
    survival = np.ones(len(sizes))
    marginal_row = np.zeros(len(sizes))
    start = 0
    values, counts = np.unique(target, return_counts=True)
    for k, b in zip(values[::-1], counts[::-1], strict=True):
        eligible = sizes >= k
        left = int(eligible.sum()) - start
        require(left >= b, 'Insufficient threads')
        probability = b / left
        marginal_row[eligible] += survival[eligible] * probability * k / sizes[eligible]
        survival[eligible] *= 1. - probability
        start += int(b)
    np.testing.assert_allclose(marginal_row @ sizes, target.sum(), rtol=1e-11)
    np.testing.assert_allclose((1. - survival).sum(), len(target), rtol=1e-11)
    require(marginal_row.min() >= 0 and marginal_row.max() <= 1. + 1e-12, 'Probability')
    return marginal_row


def standardize(size_per_row, ids):
    """Expected inclusion for a uniform redraw within each corpus size stratum."""
    _, strata, count = np.unique(size_per_row, return_inverse=True, return_counts=True)
    return (np.bincount(strata[ids], minlength=len(count)) / count)[strata]


def explain(q, docs, per_doc, true_cost, probability, n):
    require(probability.shape == (docs.rows,) and probability.min() >= 0, 'Dimension')
    np.testing.assert_allclose(probability.sum(), n, rtol=1e-11)
    scaled = probability * (docs.rows / n)
    expected_df = docs.matrix.T @ scaled
    visits = np.add.reduceat(expected_df[q.indices], q.offset[:-1])
    np.testing.assert_allclose(scaled @ per_doc, visits.sum(), rtol=1e-10)
    return dict(
        mean_error=float(visits.mean() / true_cost.mean() - 1.),
        p95_of_expectations_error=float(p95(visits) / p95(true_cost) - 1.),
        probability_min=float(probability.min()), probability_max=float(probability.max()),
        total_variation=float(np.abs(scaled - 1.).mean() / 2))


def analyze(l2, previous):
    root = Path(l2) / 'results'
    a, src = parent(root, 'j6401', DATA)
    b, enc = parent(root, 'j6402', CODES)
    require(enc['parent'] == DATA and previous['codes'] == CODES and previous['data'] == DATA,
            'Parents')
    selected, outside, threads = manifest(a, src)
    docs = blocks(b, enc['files'], 'document')
    q = blocks(b, enc['files'], 'query')
    groups = Groups(threads, selected)
    sizes = groups.size[groups.group]
    cost = q.work(docs.df)
    per_doc = docs.matrix @ q.df
    require(docs.rows == N and docs.matrix.nnz == previous['postings'] and q.rows == 256
            and cost.sum() == per_doc.sum() == previous['key_visits']
            and p95(cost) == previous['p95'], 'Frozen support')
    probability = marginal(groups.size, groups.target)[groups.group]
    t = explain(q, docs, per_doc, cost, probability, len(selected))
    t['draw_mean_error'] = float(np.mean([d['T']['mean_error'] for d in previous['draws']]))
    t['draw_minus_expectation'] = t['draw_mean_error'] - t['mean_error']
    info = dict(T=t, source=PIN, queries=q.rows, rows=docs.rows, census_threads=len(groups.size))
    for name, ids in [('J', selected), ('Jout', outside)]:
        mix = standardize(sizes, ids)
        row = explain(q, docs, per_doc, cost, mix, len(ids))
        observed = per_doc[ids].sum() * float(N) / len(ids) / cost.sum() - 1.
        within = float(per_doc[ids].sum() - mix @ per_doc) * N / len(ids) / cost.sum()
        np.testing.assert_allclose([observed, row['mean_error'] + within],
                                   previous[name]['mean_error'], atol=1e-10, rtol=0.)
        row.update(within_size=within, observed=float(observed))
        info[name] = row
    require(parent(root, 'j6401', DATA)[1] == src and parent(root, 'j6402', CODES)[1] == enc,
            'Snapshot')
    return info
