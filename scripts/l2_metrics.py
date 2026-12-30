"""L2.0/1 TRAIN diagnostics. No implicit judgments or tie-breaking by ID."""

import numpy as np

GAIN = np.array([0., .01, .1, 1.])


def one(scores, labels):
    gains = GAIN[labels]
    discount = 1. / np.log2(2. + np.arange(len(gains)))
    discount[10:] = 0.
    ideal = np.sort(gains)[::-1] @ discount
    order = np.argsort(-scores, kind='stable')
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(scores[order]))]
    counts = np.diff(np.r_[starts, len(gains)])
    expected = np.add.reduceat(gains[order], starts) / counts
    dcg = expected @ np.add.reduceat(discount, starts)
    i, j = np.nonzero(labels[:, None] > labels)
    gap = scores[i] - scores[j]
    pair = ((gap > 0) + .5 * (gap == 0)).mean() if i.size else np.nan
    return (dcg / ideal if ideal else 0.), pair


def evaluate(scores, grade, length):
    if (scores.shape != grade.shape or length.sum() != len(scores)
            or not np.isfinite(scores).all() or not (length > 0).all()
            or not np.isin(grade, np.arange(4)).all()):
        raise ValueError('Invalid judged rows')
    slices = [slice(b - n, b) for b, n in zip(length.cumsum(), length)]
    return np.asarray([one(scores[s], grade[s]) for s in slices])


def delta(a, b):
    d = np.asarray(a - b, dtype=np.float64)
    if not np.isfinite(d).all() or d.ndim != 1 or not d.size:
        raise ValueError('Invalid paired values')
    rng = np.random.default_rng(22001)
    means = np.concatenate([rng.choice(d, (64, d.size)).mean(1)
                            for _ in range(64)])
    return dict(mean=float(d.mean()), ci=np.quantile(means, [.025, .975]).tolist(),
                better=int((d > 0).sum()), worse=int((d < 0).sum()))


def describe(q, d, length):
    """Raw dot products within lists. DF counts all titles in this panel."""
    if (q.shape[0] != len(length) or d.shape[0] != length.sum()
            or q.shape[1] != d.shape[1]):
        raise ValueError('Code/roster misalignment')
    for x in (q, d):
        if (not x.has_canonical_format or not np.isfinite(x.data).all()
                or not (x.data > 0).all() or not (np.diff(x.indptr) > 0).all()):
            raise ValueError('Invalid sparse representation')
    rows = np.repeat(np.arange(len(length)), length)
    dots = q[rows].multiply(d).sum(axis=1)
    work = np.asarray(q.sign() @ d.getnnz(axis=0).astype(np.float64)).ravel()
    return np.asarray(dots).ravel(), dict(
        query_nnz=int(q.nnz), doc_nnz=int(d.nnz), visits=float(work.mean()),
        p95=float(np.percentile(work, 95)), max_q=int(np.diff(q.indptr).max()),
        max_d=int(np.diff(d.indptr).max()))


def summarize(scores, grades, length):
    metrics, rows = {}, {}
    for name, values in scores.items():
        if not np.std(values) > 0:
            raise ValueError('Collapsed scores: ' + name)
        ndcg, pairs = evaluate(values, grades, length).T
        informative = np.isfinite(pairs)
        if not informative.any():
            raise ValueError('No strict preferences')
        metrics[name] = dict(ndcg=float(ndcg.mean()),
                             accuracy=float(pairs[informative].mean()))
        rows[name] = ndcg
    contrasts = [('multi', 'english'), ('multi', 'multi_native'),
                 ('english', 'english_native'), ('teacher', 'blank'),
                 ('teacher', 'english'), ('teacher', 'multi')]
    changes = {a + '-' + b: delta(rows[a], rows[b]) for a, b in contrasts}
    eligible = all(changes['teacher-' + b]['ci'][0] > 0
                   for b in ('blank', 'english', 'multi'))
    return dict(scores=metrics, changes=changes, informative=int(informative.sum()),
                no_positive=int((np.maximum.reduceat(
                    grades, np.r_[0, length.cumsum()[:-1]]) == 0).sum()),
                teacher_candidate=bool(len(length) == 2048 and eligible))
