"""Decompose the offline teacher using only other TRAIN query blocks."""

import numpy as np

from l2_metrics import delta, evaluate


def project(q, d, dense, sizes, block=32):
    n = len(sizes)
    if (q.ndim != 2 or d.ndim != 2 or q.shape != (n, d.shape[1]) or min(sizes) < 1
            or block < 1 or n % (2 * block) or d.shape[0] != sizes.sum()
            or dense.shape != (len(d),)):
        raise ValueError('Misaligned complete blocks')
    total = q.sum(axis=0, dtype=float)
    p = np.empty(len(d), dtype=float)
    wrong = np.empty(len(d), dtype=float)
    offsets = np.r_[0, sizes.cumsum()]
    for i in range(0, n, block):
        stop = i + block
        sl = slice(offsets[i], offsets[stop])
        mean = (total - q[i:stop].sum(axis=0, dtype=float)) / (n - block)
        titles = d[sl].astype(float)
        p[sl] = titles @ mean
        rotate = (i + n // 2) % n
        queries = np.repeat(q[rotate:rotate + block], sizes[i:stop], axis=0)
        wrong[sl] = np.einsum('ij,ij->i', queries, titles) - p[sl]
    return dict(prior=p, centered=dense - p, wrong=wrong)


def compare(data, grades, sizes):
    scores = {k: evaluate(v, grades, sizes) for k, v in data.items()}
    valid = np.isfinite(scores['zero'][:, 1])
    if not all(np.array_equal(valid, np.isfinite(s[:, 1])) for s in scores.values()):
        raise ValueError('Changed strict panel')
    stats = {k: dict(zip(('ndcg', 'strict'), np.nanmean(x, axis=0).tolist())) for k, x in scores.items()}
    contrasts = {k: dict(ndcg=delta(scores['centered'][:, 0], x[:, 0]),
                         strict=delta(scores['centered'][valid, 1], x[valid, 1]))
                 for k, x in scores.items() if k != 'centered'}
    checks = {k: item['ndcg']['ci'][0] > 0 and
              item['ndcg']['mean'] >= {'dense': .001, 'zero': .005}.get(k, 0.)
              for k, item in contrasts.items()}
    checks['strict'] = contrasts['dense']['strict']['mean'] >= -.002
    return dict(stats=stats, checks=checks, contrasts=contrasts, eligible=all(checks.values()),
                lists=len(sizes), strict_lists=int(valid.sum()), titles=int(sizes.sum()))
