"""L2.3b: positive exposure and missing judgments, without implied negatives."""

from collections import Counter

import numpy as np
from scipy import sparse

from l2_budget import bag
from l2_metrics import delta


def bm25(questions, documents):
    """Same JP b01 counts; all provided documents must belong to FIT."""
    df = Counter()
    lengths = []
    for title in documents:
        v = bag(title, 'jp')
        lengths.append(sum(v.values()))
        df.update(v.keys())
    vocab = {term: col for col, term in enumerate(sorted(df))}
    avg = max(1., np.mean(lengths))

    def rows(texts, is_query):
        indices, weights, ptr = [], [], [0]
        for i, text in enumerate(texts):
            v = bag(text, 'jp')
            for key in sorted(v):
                if key not in vocab:
                    continue
                indices.append(vocab[key])
                if is_query:
                    value = np.log((1. + len(documents)) / (.5 + df[key]))
                else:
                    scale = 1.2 * (.25 + .75 * lengths[i] / avg)
                    value = 2.2 * v[key] / (scale + v[key])
                weights.append(value)
            ptr.append(len(indices))
        return sparse.csr_matrix((weights, indices, ptr), shape=(len(texts), len(vocab)),
                                 dtype=np.float64)
    return rows(questions, True), rows(documents, False)


def fraction(scores, ids, k):
    if k < 1 or k > len(scores):
        raise ValueError('Cutoff outside the pool')
    cut = np.partition(scores, len(scores) - k)[len(scores) - k]
    share = (k - np.count_nonzero(scores > cut)) / np.count_nonzero(scores == cut)
    return (scores[ids] > cut).astype(float) + share * (scores[ids] == cut)


def exposure(scores, a, b, grade):
    """Within-list product IDs are exactly the contiguous [a, b) block."""
    if (not 0 <= a < b <= len(scores) or b - a != len(grade)
            or not np.isfinite(scores).all() or not np.isin(grade, np.arange(4)).all()):
        raise ValueError('Judgment or score mismatch')
    e = grade == 3
    p, q = [fraction(scores, slice(a, b), k) for k in (10, 100)]
    return [q[e].mean() if e.any() else np.nan, p[e].sum(), 1. - p.sum() / 10.,
            1. - q.sum() / 100., p[grade == 0].sum() / 10.]


def distribution(x):
    return dict(mean=float(np.mean(x)), p95=float(np.percentile(x, 95)),
                max=int(np.max(x)))


def postings(q, d):
    if any(not x.has_canonical_format or (x.data <= 0).any()
           or not np.isfinite(x.data).all() for x in (q, d)):
        raise ValueError('Posting integrity')
    return np.asarray(q.sign().astype(np.int64) @ d.getnnz(axis=0)).ravel()


def rollup(values):
    out, intervals = {}, {}
    mask = np.isfinite(values['lexical'][:, 0])
    if not mask.any():
        raise ValueError('No exact matches')
    for name, rows in values.items():
        if not np.array_equal(mask, np.isfinite(rows[:, 0])) or not np.isfinite(rows[:, 1:]).all():
            raise ValueError('Unpaired exposure')
        out[name] = dict(zip(('known_e_100', 'count_e_10', 'unknown_10', 'unknown_100', 'irrelevant_10'),
                             np.nanmean(rows, axis=0).tolist()))
    for a, b in [('hybrid', 'lexical'), ('hybrid', 'sparse'), ('hybrid', 'dense'),
                 ('hybrid', 'dense_mix'), ('dense_mix', 'dense')]:
        if a in values and b in values:
            intervals[a + '-' + b] = delta(values[a][mask, 0], values[b][mask, 0])
    return dict(lists=len(mask), with_e=int(mask.sum()), rates=out, known_e_100_changes=intervals)


def pool(sizes, y, matrices, refs, scales, dense=None):
    ends = sizes.cumsum()
    count = int(ends[-1])
    if len(y) != count or count < 100 or not (sizes > 0).all():
        raise ValueError('Incomplete FIT')
    work = {}
    for name, (q, d) in matrices.items():
        if (q.shape[0], d.shape[0]) != (len(sizes), count):
            raise ValueError('Role size')
        work[name] = postings(q, d)
    work['hybrid'] = work['sparse'] + work['lexical']
    channels = ['lexical', 'sparse', 'hybrid']
    if dense is not None:
        channels.extend(['dense', 'dense_mix'])
    values = {k: np.empty((len(sizes), 5)) for k in channels}
    support = {k: [] for k in ('lexical', 'sparse', 'hybrid', 'both')}
    right = {k: d.tocsc().T for k, (_, d) in matrices.items()}
    for start in range(0, len(sizes), 16):
        stop = min(len(sizes), start + 16)
        scores = {k: (q[start:stop] @ right[k]).toarray() for k, (q, _) in matrices.items()}
        x, v = scores['lexical'] > 0., scores['sparse'] > 0.
        for name, mask in [('lexical', x), ('sparse', v), ('hybrid', x | v), ('both', x & v)]:
            support[name].extend(mask.sum(axis=1))
        c = scales['hybrid']
        scores['hybrid'] = scores['sparse'] / c['scale']['matched'] + (
            c['alpha'] * scores['lexical'] / c['scale']['lexical'])
        if dense is not None:
            q, d = dense
            c = scales['dense']
            scores['dense'] = (q[start:stop] @ d.T).astype(float)
            scores['dense_mix'] = scores['dense'] / c['dense'] + c['alpha'] * scores['lexical'] / c['lexical']
        for i in range(start, stop):
            b = int(ends[i])
            a = b - int(sizes[i])
            for name in channels:
                z = scores[name][i - start]
                if name in refs:
                    rtol, atol = (0., 1.e-10) if name == 'lexical' else (1.e-5, 2.e-6)
                    if not np.allclose(z[a:b], refs[name][a:b], rtol=rtol, atol=atol):
                        raise ValueError('Pooled score drift ' + name)
                values[name][i] = exposure(z, a, b, y[a:b])
    if any((np.asarray(support[k]) > work[k]).any() for k in work):
        raise ValueError('Visit accounting')
    return dict(**rollup(values), documents=count,
                postings={k: int(d.nnz) for k, (_, d) in matrices.items()},
                visits={k: distribution(v) for k, v in work.items()},
                reached={k: distribution(v) for k, v in support.items()})
