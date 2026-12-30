"""Exact offline leave-one-key-out rank diagnostics for a fixed hybrid.

Each column is (ascending document positions, positive binary64 increments).
Supply the same multiplications and order as the scorer: semantic keys,
then distinct matched lexical columns. Never renormalize the survivors.
"""

from math import fsum

import numpy as np

from l3_graded import D
from l3_supply import require

K = 100
CHUNK = 16384


def _accumulate(n, columns):
    scores = np.zeros(n, dtype=np.float64)
    touches = np.zeros(n, dtype=np.int64)
    for docs, values in columns:
        require(docs.ndim == 1 and docs.dtype.kind in 'iu'
                and (not len(docs) or (0 <= docs[0] and docs[-1] < n
                     and (docs[1:] > docs[:-1]).all())), 'Posting order')
        require(values.shape == docs.shape and values.dtype == np.float64
                and np.isfinite(values).all() and (values > 0).all(), 'Increments')
        with np.errstate(over='ignore'):
            scores[docs] += values
        touches[docs] += 1
    require(np.isfinite(scores).all(), 'Total overflow')
    return scores, touches


def _rows(columns, rows):
    """Small row slice, in canonical addition order, without a corpus matrix."""
    out = np.zeros((len(columns), len(rows)), dtype=np.float64)
    for part, (docs, values) in zip(out, columns):
        if not len(docs):
            continue
        # Avoid widening an entire posting list for each searchsorted call.
        at = np.flatnonzero(rows <= docs[-1])
        pos = docs.searchsorted(rows[at].astype(docs.dtype))
        hit = docs[pos] == rows[at]
        part[at[hit]] = values[pos[hit]]
    return out


def _replay(parts, skip):
    scores = np.zeros(parts.shape[1])
    for i, part in enumerate(parts):
        if i != skip:
            scores += part
    return scores


def _credit(ascending, resident, inserted, gains, useful):
    """Replace one row at a time, removing its resident copy even in ties."""
    hi = ascending.searchsorted(inserted, side='right')
    lo = ascending.searchsorted(inserted)
    above = len(ascending) - hi - (resident > inserted)
    tied = hi - lo + 1 - (resident == inserted)
    out = np.zeros((len(inserted), 2))
    for i in np.flatnonzero((inserted > 0) & (above < K)):
        start, size = int(above[i]), int(tied[i])
        require(0 <= start and size >= 1, 'Invalid rank')
        out[i, 0] = gains[i] * fsum(D[start:start + size]) / size
        out[i, 1] = useful[i] * min(K - start, size) / size
    return out


def _frontier(columns, skip, order, original, seed, threshold):
    # Every row below threshold stays below it. Retain the entire tie.
    lo = min(len(order) - len(seed), int(original.searchsorted(threshold)))
    tail = order[lo:len(order) - len(seed)]
    values = original[lo:].copy()
    values[-len(seed):] = seed
    for start in range(0, len(tail), CHUNK):
        batch = tail[start:start + CHUNK]
        values[start:start + len(batch)] = _replay(_rows(columns, batch), skip)
    values.sort()
    return values


def measure(n, columns, ids, grades):
    """Return base and per-key diagnostics. Call only on an aligned snapshot.

    Two metrics in every effect vector: linear nDCG@10, useful Recall@100.
    A key index denotes its input position. Visits are logical posting entries,
    not distinct documents, index sizes, or execution time.
    """
    require(type(n) is int and n > 0, 'Corpus size')
    cols = [(np.asarray(i), np.asarray(v)) for i, v in columns]
    ids, grades = np.asarray(ids), np.asarray(grades)
    require(ids.ndim == 1 and len(ids) and ids.dtype.kind in 'iu'
            and ids.min() >= 0 and ids.max() < n and len(set(ids)) == len(ids), 'Judgments')
    require(grades.shape == ids.shape and grades.dtype.kind in 'iu'
            and grades.min() >= 0 and grades.max() <= 3, 'Grades')
    ideal = fsum(g * w for g, w in zip(sorted(map(int, grades), reverse=True), D))
    gain = grades / (ideal or 1.)
    good = grades >= 2
    useful = good / (int(good.sum()) or 1)

    scores, touches = _accumulate(n, cols)
    active = np.flatnonzero(scores)
    order = active[scores[active].argsort()]
    original = scores[order]
    observed = scores[ids]
    before = _credit(original, observed, observed, gain, useful)
    result = dict(eligible=len(active), visits=sum(len(i) for i, _ in cols),
                  metrics=before.sum(axis=0), omissions=[])
    if not cols:
        return result

    # A fixed witness set certifies a *lower* bound on the new kth score.
    # Include labels separately; never use them to choose the witnesses.
    witness = order[-2 * K:]
    parts = _rows(cols, np.concatenate((witness, ids.astype(np.intp))))
    require(np.array_equal(_replay(parts, None), np.r_[scores[witness], observed]),
            'Witness drift')
    for j, (docs, _) in enumerate(cols):
        replay = _replay(parts, j)
        seed, changed = replay[:len(witness)], replay[len(witness):]
        if len(seed) >= K:
            threshold = np.partition(seed, -K)[-K]
        else:
            threshold = 0.
        field = (_frontier(cols, j, order, original, seed, threshold)
                 if len(seed) else original)
        # A target outside the retained prefix cannot enter, even with its
        # original score, since at least K other rows reach the threshold.
        after = _credit(field, changed, changed, gain, useful)
        own_only = _credit(original, observed, changed, gain, useful)
        rest_only = _credit(field, changed, observed, gain, useful)
        loss = ((before - own_only) + (rest_only - after)) * .5
        relief = ((rest_only - before) + (after - own_only)) * .5
        require(loss.min() >= -1.e-12 and relief.min() >= -1.e-12
                and np.max(abs((after - before) - (relief - loss))) <= 1.e-12,
                'Marginal attribution')
        lost = int(np.count_nonzero(touches[docs] == 1))
        result['omissions'].append(dict(
            visits_saved=len(docs), eligible_lost=lost,
            useful_lost=int(np.count_nonzero(good & (observed > 0) & (changed == 0))),
            prefix=len(field), metrics=after.sum(axis=0),
            self_loss=loss.sum(axis=0), rival_relief=relief.sum(axis=0)))
    return result
