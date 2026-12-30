"""Offline interval certificates for the existing nonnegative sparse readout.

Synthetic integration only. The caller owns source, position and grade
authentication. No identifiers or competitor scores in the supplement.
"""

from math import fsum

import numpy as np

from l3_graded import D
from l3_stream import TILE
from l3_supply import require
from l3_train_readout import blocks, project, summarize


GUARD = 1.e-9
CUT = 100


def optimistic(grades, lower, upper, external):
    """Separate each linear grade into binary layers. Ties favor the layer."""
    require(grades.ndim == 1 and grades.dtype.kind in 'iu' and len(grades)
            and grades.min() >= 0 and grades.max() <= 3, 'Labels')
    require(lower.shape == upper.shape == grades.shape and external.ndim == 1
            and len(external) <= CUT and np.isfinite(lower).all()
            and np.isfinite(external).all() and np.all(external >= 0.)
            and np.all(lower >= 0.) and np.all(upper >= lower), 'Score box')
    ideal = fsum(g * w for g, w in zip(sorted(map(int, grades), reverse=True), D))
    gains = []
    for h in (1, 2, 3):
        positive = grades >= h
        rivals = np.sort(np.concatenate((lower[~positive], external)))
        best = np.sort(upper[positive & (upper > 0.)])[::-1][:CUT]
        ahead = len(rivals) - rivals.searchsorted(best, side='right')
        ranks = np.arange(len(best)) + ahead
        gains.extend(D[i] for i in ranks[ranks < len(D)])
        if h == 2:
            recall = int((ranks < CUT).sum()) / max(int(positive.sum()), 1)
    return dict(ndcg10=fsum(gains) / (ideal or 1.), recall100=recall)


def _impacts(index, keys, ids):
    """Gather judged coordinates from canonical CSC tiles, not the corpus."""
    result = np.zeros((len(ids), len(keys)))
    for i in np.unique(ids // TILE):
        tile = index.tiles[i]
        a, b = ids.searchsorted([i * TILE, (i + 1) * TILE])
        local = (ids[a:b] - i * TILE).astype(np.uint16)
        for j, key in enumerate(keys):
            left, right = tile.ptr[key:key + 2]
            if left == right:
                continue
            rows = tile.local[left:right]
            at = rows.searchsorted(local).clip(max=len(rows) - 1)
            hit = np.flatnonzero(rows[at] == local)
            result[a + hit, j] = tile.impact[left + at[hit]]
    return result


def band_max(w, x):
    """Maximize each row separately in the mass-preserving [0.5w,1.5w] band."""
    order = np.argsort(-x, axis=1)
    capacity = w[order]
    filled = np.minimum(capacity.cumsum(axis=1), .5 * w.sum())
    extra = np.diff(filled, axis=1, prepend=0.)
    return ((.5 * capacity + extra) * np.take_along_axis(x, order, axis=1)).sum(1)


def _largest(old, floor, judged):
    # Exclude all judgments here. Each layer restores just its nonmembers.
    floor[judged] = 0.
    joined = np.concatenate((old, floor[floor > 0.]))
    if len(joined) <= CUT:
        return joined
    joined.partition(-CUT)
    return joined[-CUT:].copy()


def _check_scores(scores, sem, lexical):
    raw = sem + lexical
    require(np.isfinite(raw).all() and np.all(sem >= 0.) and np.all(lexical >= 0.)
            and np.all(abs(scores[:, 0] - raw) <= GUARD * raw), 'Frozen components')
    mixed = scores[:, :-2]
    require(np.all(mixed.min(axis=1) >= (1. - GUARD) * (lexical + .5 * sem))
            and np.all(mixed.max(axis=1) <= (1. + GUARD) * (lexical + 1.5 * sem)),
            'Out-of-band stream')


def _observe(index, query, stream, alpha, ids, grades):
    """Wrap the original reader; retain only two short unjudged frontiers."""
    ids, grades = np.asarray(ids), np.asarray(grades)
    require(ids.shape == grades.shape and ids.ndim == 1, 'Position shape')
    order = ids.argsort()
    ids, grades = ids[order], grades[order]
    histories = [np.empty(0), np.empty(0)]
    judged = np.empty((len(ids), len(query.weights) + 2))

    def tapped():
        for block in stream:
            start, scores, _, _ = block
            require(scores.shape[1] == judged.shape[1], 'Column coverage')
            sem, lex = scores[:, -2], alpha * scores[:, -1]
            _check_scores(scores, sem, lex)
            a, b = ids.searchsorted([start, start + len(sem)])
            rows = ids[a:b].astype(np.intp) - start
            judged[a:b] = scores[rows]
            for j, floor in enumerate((lex + .5 * sem, lex)):
                histories[j] = _largest(histories[j], floor, rows)
            yield block

    metrics = summarize(tapped(), index.n, ids, grades, trace=True)
    x = _impacts(index, query.keys.astype(np.intp), ids.astype(np.intp))
    # Same key order as blocks. The hybrid accumulates scaled terms one
    # by one, not alpha times the final raw lexical accumulator.
    parts = np.zeros_like(judged[:, :-2])
    for column, weights in zip(x.T, query.weights.T, strict=True):
        parts += column[:, None] * weights
    require(np.array_equal(judged[:, -2], parts[:, 0]), 'Semantic coordinates')
    lexical = alpha * judged[:, -1]
    expected = parts + lexical[:, None]
    require(np.all(abs(judged[:, :-2] - expected) <= GUARD * expected),
            'Judged components')

    w = query.weights[0]
    sem = parts[:, 0]
    zero = np.zeros_like(lexical)
    live = (sem + lexical) > 0.
    cases = (
        ('band', lexical + .5 * sem, lexical + band_max(w, x), histories[0]),
        ('mass', lexical, lexical + w.sum() * x.max(axis=1), histories[1]),
        ('scale', lexical, np.where(sem > 0., np.inf, lexical), histories[1]),
        ('support', zero, np.where(live, np.inf, 0.), np.empty(0)),
    )
    caps = {}
    prior = {k: max(row[k] for row in metrics[:-2]) for k in ('ndcg10', 'recall100')}
    for name, lower, upper, ext in cases:
        require(np.array_equal(upper > 0., live), 'Eligibility')
        now = optimistic(grades, lower * (1. - GUARD), upper * (1. + GUARD),
                         ext * (1. - GUARD))
        require(all(prior[k] <= now[k] + 1.e-11 <= 1. + 2.e-11 for k in prior),
                'Inconsistent ceiling')
        caps[name] = prior = now
    return metrics, caps


def observe(index, lexical, order, inputs, matrices, terms, alpha, ids, grades):
    """Generated rehearsal only; does not replace the approved scorer."""
    query = project(*inputs, matrices)
    require(len(terms) <= 65536, 'Query too long')
    stream = blocks(index, query.keys, query.weights, lexical, terms,
                    alpha, lexical_order=order)
    return _observe(index, query, stream, alpha, ids, grades)
