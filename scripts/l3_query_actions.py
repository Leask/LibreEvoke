"""Finite query supports under a joint posting cap; offline exact replay."""

from itertools import combinations
from math import fsum
from typing import NamedTuple

import numpy as np

from l3_graded import LIMIT, frontier, readout
from l3_supply import require


class Menu(NamedTuple):
    keys: np.ndarray
    df: np.ndarray
    weights: np.ndarray
    moves: tuple
    work: np.ndarray


def menu(keys, native, df, *, cap=64, band=8):
    """No labels, document scores or posting contents. Moves use column indices."""
    keys, native, df = map(np.asarray, (keys, native, df))
    require(type(cap) is int and 1 <= cap <= 64 and type(band) is int and 1 <= band <= 8, 'Band')
    require(keys.ndim == 1 and keys.dtype.kind in 'iu' and 0 < len(keys) <= 128
            and keys.min() >= 0 and len(set(keys)) == len(keys), 'Native keys')
    require(native.shape == keys.shape and native.dtype.kind == 'f' and native.itemsize <= 8
            and np.isfinite(native).all() and native.min() > 0, 'Native scores')
    require(df.shape == keys.shape and df.dtype.kind in 'iu' and df.min() >= 0
            and int(df.max()) <= np.iinfo(np.int64).max // len(keys), 'Posting counts')
    order = np.lexsort((keys, -native))
    k = min(cap, len(keys))
    keep = order[:k]
    remove = keep[max(0, k - band):]
    offer = [i for i in order[k:k + band] if df[i] > 0]
    base = np.zeros(len(keys))
    base[keep] = native[keep]
    moves = [((), ())]
    weights = [base]
    for size in (1, 2):
        for old in combinations(remove, size):
            release = sum(int(df[i]) for i in old)
            for new in combinations(offer, size):
                if sum(int(df[i]) for i in new) <= release:
                    row = base.copy()
                    for i, j in zip(old, new, strict=True):
                        row[i], row[j] = 0., base[i]
                    weights.append(row)
                    moves.append((old, new))
    table = np.stack(weights)
    cost = df.astype(np.int64)
    work = (table > 0) @ cost
    require(np.all(work <= work[0]), 'Budget')
    result = Menu(keys.copy(), cost, table, tuple(moves), work)
    for arr in (result.keys, cost, table, work):
        arr.setflags(write=False)
    return result


class Contrasts(NamedTuple):
    direct: dict
    funded: dict
    unresolved: tuple


def contrasts(options, values):
    """Test additive utilities on the legal menu, not on hypothetical singles.

    Keys are menu rows. A funded residual compares one marginal against
    its mean for all *other* partners of the same unaffordable transition.
    """
    values = np.asarray(values, dtype=np.float64)
    require(values.shape == (len(options.moves),) and np.isfinite(values).all(), 'Action values')
    base = float(values[0])
    singles, direct, groups = {}, {}, {}
    for i, (old, new) in enumerate(options.moves[1:], start=1):
        pairs = tuple(zip(old, new, strict=True))
        if len(pairs) == 1:
            singles[pairs[0]] = float(values[i])
            continue
        a, b = pairs
        if a in singles and b in singles:
            direct[i] = fsum((values[i], base, -singles[a], -singles[b]))
            continue
        # Two positive cost deltas cannot fit a non-increasing sum.
        if a in singles:
            a, b = b, a
        require(b in singles, 'Missing funding single')
        groups.setdefault(a, []).append((i, float(values[i]) - singles[b]))
    unresolved, funded = [], {}
    for group in groups.values():
        if len(group) == 1:
            unresolved.append(group[0][0])
            continue
        for i, effect in group:
            reference = fsum(v for j, v in group if j != i) / (len(group) - 1)
            funded[i] = effect - reference
    return Contrasts(direct, funded, tuple(sorted(unresolved)))


def accumulate(post, weights):
    """Ordered FP64 additions, including each lexical term individually."""
    scores = np.zeros(post.shape[1])
    for i in np.flatnonzero(weights):
        start, end = post.indptr[i:i + 2]
        scores[post.indices[start:end]] += weights[i] * post.data[start:end]
    require(np.isfinite(scores).all(), 'Overflow')
    return scores


def table(options, lexical, post):
    """Slice both channels from one hard-ordered full dictionary."""
    require(post.format == 'csr' and post.ndim == 2 and post.shape[1] > 0
            and post.dtype == np.float64, 'Posting layout')
    require(isinstance(lexical, dict) and all(type(i) is int for i in lexical), 'Lexical IDs')
    suffix_ids = sorted(lexical)
    require(int(options.keys.max()) < post.shape[0] and (not suffix_ids or
            int(options.keys.max()) < suffix_ids[0] <= suffix_ids[-1] < post.shape[0]), 'Dictionary')
    lexical = np.array([lexical[i] for i in suffix_ids], dtype=np.float64)
    require(lexical.ndim == 1 and np.isfinite(lexical).all() and np.all(lexical > 0), 'Lexical')
    k = len(options.keys)
    row_ids = np.concatenate((options.keys.astype(np.intp), np.asarray(suffix_ids, dtype=np.intp)))
    post = post[row_ids]
    require(np.isfinite(post.data).all() and np.all(post.data > 0), 'Posting values')
    require(np.array_equal(np.diff(post.indptr)[:k], options.df), 'DF mismatch')
    # Check actual rows even when a stale SciPy canonical flag says True.
    for first, last in zip(post.indptr[:-1], post.indptr[1:], strict=True):
        docs = post.indices[first:last]
        require(0 <= first <= last and (not len(docs) or (
            docs[0] >= 0 and docs[-1] < post.shape[1] and np.all(docs[1:] > docs[:-1])
        )), 'Posting order')
    suffix = np.broadcast_to(lexical, (len(options.moves), len(lexical)))
    weights = np.column_stack((options.weights, suffix))
    order = np.r_[options.keys.argsort(), np.arange(k, len(lexical) + k)]
    return post[order], weights[:, order]


def band_rows(post, weights, ids):
    """Preserve positives down to LIMIT inclusive of ties, plus every judgment."""
    floor = accumulate(post, weights.min(axis=0))
    ceiling = accumulate(post, weights.max(axis=0))
    bound = 0.
    if len(floor) >= LIMIT:
        floor.partition(-LIMIT)
        bound = floor[-LIMIT]
    keep = (ceiling >= bound) & (ceiling > 0.)
    keep[ids] = True
    return np.flatnonzero(keep)


def replay(options, lexical, post, ids, grades):
    """Yield judged scores and full ranking metrics, not a global hit count.

    Caller binds the frozen snapshot, native projection and judgment IDs.
    This is not the serving path or a corpus of training negatives.
    """
    post, weights = table(options, lexical, post)
    ids, grades = np.asarray(ids), np.asarray(grades)
    require(ids.ndim == 1 and len(ids) and ids.dtype.kind in 'iu' and ids.min() >= 0
            and ids.max() < post.shape[1] and np.all(ids[1:] > ids[:-1]), 'Judgment order')
    require(grades.shape == ids.shape and grades.dtype.kind in 'iu'
            and grades.min() >= 0 and grades.max() <= 3, 'Grades')
    keep = band_rows(post, weights, ids)
    at = keep.searchsorted(ids)
    subset = post[:, keep]
    for row in weights:
        scores = accumulate(subset, row)
        head, extra, observed, _ = frontier([(0, scores)], len(keep), at, True)
        yield observed, readout(head, extra, observed, grades, True), len(keep)
