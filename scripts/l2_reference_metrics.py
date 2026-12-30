"""Signed dense ranking and unlabelled global scale for L2.88."""

import math

import numpy as np


def centered(row):
    """One row of the global squared norm, including all duplicated IDs."""
    v = np.asarray(row, dtype=np.float64)
    if v.ndim != 1 or not v.size or not np.isfinite(v).all():
        raise ValueError('Bad scores')
    z = v - v.mean()
    return float(z @ z)


def coefficient(dense, lexical):
    d, b = np.asarray(dense, dtype=float), np.asarray(lexical, dtype=float)
    if (d.shape != b.shape or d.ndim != 1 or not np.isfinite([d, b]).all()
            or np.any(d < 0.) or np.any(b < 0.) or not d.any() or not b.any()):
        raise ValueError('Invalid channel energies')
    return math.sqrt(math.fsum(d) / math.fsum(b))


def exhaustive(row, ids, grades):
    """Independent descending sort; count slots explicitly at both cutoffs."""
    ranked = np.sort(row)[::-1]
    hits, dcg, cov = 0., 0., 0.
    yes = row[ids[grades == 3]]
    no = row[ids[grades == 1]]
    for i, grade in zip(ids, grades, strict=True):
        ranks = np.flatnonzero(ranked == row[i])
        top = ranks[ranks < 10]
        cov += len(top) / len(ranks)
        if grade == 3:
            hits += np.count_nonzero(ranks < 100) / len(ranks)
            dcg += sum(1. / math.log2(2 + j) for j in top) / len(ranks)
    ideal = sum(1. / math.log2(2 + j) for j in range(min(len(yes), 10)))
    wins = sum(.5 if a == b else float(a > b) for a in yes for b in no)
    return np.array([dcg / ideal, hits / len(yes), cov / 10., wins / (len(yes) * len(no))])


def signed(row, truth, verify=False):
    """No positive-score gate. A tied group shares the occupied ranks."""
    ids, grades, chosen = truth
    if (row.ndim != 1 or not np.isfinite(row).all() or ids.ndim != 1
            or ids.dtype.kind not in 'iu' or len(np.unique(ids)) != len(ids)
            or np.any(ids < 0) or np.any(ids >= len(row)) or ids.shape != grades.shape
            or set(grades) != {1, 3} or np.any(chosen)):
        raise ValueError('Bad FIT row')
    positive = grades == 3
    local = row[ids]
    above = np.array([np.count_nonzero(row > x) for x in local])
    tied = np.array([np.count_nonzero(row == x) for x in local])
    end = above + tied
    cumulative = np.r_[0., np.cumsum(1. / np.log2(np.arange(2., 12.)))]
    mass = (cumulative[end.clip(max=10)] - cumulative[above.clip(max=10)]) / tied
    discount = mass[positive].sum() / cumulative[min(10, positive.sum())]
    recall = ((end.clip(max=100) - above.clip(max=100)) / tied)[positive].mean()
    coverage = ((end.clip(max=10) - above.clip(max=10)) / tied).sum() / 10.
    pairs = local[positive, None] - local[~positive]
    result = np.array([discount, recall, coverage, .5 + .5 * np.sign(pairs).mean()])
    if verify:
        np.testing.assert_allclose(result, exhaustive(row, ids, grades), rtol=0., atol=1.e-12)
    return result
