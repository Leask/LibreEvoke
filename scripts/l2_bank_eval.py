"""Score a complete exposed DEV pool. Only judged items contribute labels."""

from collections import Counter

import numpy as np
from scipy import sparse

from l2_budget import bag
from l2_exposure import distribution, exposure, fraction, postings
from l2_metrics import delta, evaluate


def lexical(fit, questions, documents):
    df, length = Counter(), 0
    for title in fit:
        tokens = bag(title, 'jp')
        df.update(tokens.keys())
        length += sum(tokens.values())
    avg = max(1., length / len(fit))
    docs = [bag(d, 'jp') for d in documents]
    vocab = {k: i for i, k in enumerate(sorted(set().union(*(v.keys() for v in docs))))}

    def build(rows, query):
        ix, data, ptr = [], [], [0]
        for v in rows:
            norm = 1.2 * (.25 + .75 * sum(v.values()) / avg)
            for k in sorted(v):
                if k in vocab:
                    ix.append(vocab[k])
                    data.append(np.log((1. + len(fit)) / (.5 + df[k])) if query
                                else 2.2 * v[k] / (norm + v[k]))
            ptr.append(len(ix))
        return sparse.csr_matrix((data, ix, ptr), shape=(len(rows), len(vocab)), dtype=float)
    return build([bag(q, 'jp') for q in questions], True), build(docs, False)


def account(q, d, extra=None):
    visits = postings(q, d)
    count = d.nnz
    if extra is not None:
        count += extra[1].nnz
        visits += postings(*extra)
    return dict(count=int(count), **distribution(visits))


def score(matrix, reference, y, sizes):
    if matrix.shape != (len(sizes), len(y)) or len(y) != sizes.sum():
        raise ValueError('Bad pool shape')
    rows = []
    for i, (n, b) in enumerate(zip(sizes, sizes.cumsum(), strict=True)):
        a = b - n
        z = matrix[i]
        if not np.allclose(z[a:b], reference[a:b], rtol=1.e-5, atol=2.e-6):
            raise ValueError('Original slate reconstruction')
        irr = fraction(z, slice(a, b), 100)[y[a:b] == 0].sum() / 100.
        rows.append(exposure(z, a, b, y[a:b]) + [irr])
    values = np.array(rows)
    ndcg, strict = evaluate(reference, y, sizes).T
    result = dict(zip(('known_e_100', 'count_e_10', 'unknown_10', 'unknown_100',
                       'irrelevant_10', 'irrelevant_100'), np.nanmean(values, axis=0).tolist()))
    result.update(ndcg=float(ndcg.mean()), strict=float(np.nanmean(strict)))
    return result, (values[:, 0], ndcg, strict)


def compare(stats, work, rows):
    controls = ['zero', 'C', 'Permuted', 'Anchor']
    out = {}
    for k in [*controls, 'dense', 'dense_mix']:
        values = {}
        for i, name in enumerate(('coverage', 'ndcg', 'strict')):
            a, b = rows['Real'][i], rows[k][i]
            valid = np.isfinite(a)
            if not valid.any() or not np.array_equal(valid, np.isfinite(b)):
                raise ValueError('Different support')
            values[name] = delta(a[valid], b[valid])
        out[k] = values
    checks = dict(
        coverage=min(out[k]['coverage']['mean'] for k in controls) >= .002,
        lower=out['C']['coverage']['ci'][0] > 0.,
        judged=min(stats['Real'][m] - stats[k][m] for m in ('strict', 'ndcg')
                   for k in ['zero', 'C']) >= -.002,
        cost=max(work['Real'][m] / work['zero'][m] for m in ('count', 'mean', 'p95')) <= 1.02)
    return dict(deltas=out, checks=checks, eligible=all(checks.values()))
