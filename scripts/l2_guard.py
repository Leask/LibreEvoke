"""One-step pair training under measured, equal background score drift."""

import numpy as np
from scipy.special import expit

from l1_encode import check

SEED = 27101
P = 15
MODES = ('Guard', 'Diagonal', 'Plain', 'Misaligned')


def bins(keys, impacts, df, count, width=32768):
    """The lexical category is separate from the four semantic weight bands."""
    check(len(keys) == len(impacts) and np.all(impacts > 0.), 'Query')
    result = np.full(len(keys), 4, dtype=int)
    sem = np.flatnonzero(keys < width)
    order = sem[np.lexsort((keys[sem], -impacts[sem]))]
    result[order] = np.searchsorted([4, 16, 32], np.arange(len(sem)), side='right')
    parts = np.searchsorted([count, 10 * count], df[keys].astype('i8') * 100, side='right')
    return result * 3 + parts


def features(documents, ids, keys, impacts, groups):
    """Accumulate a feature slab without copying the full transposed index."""
    check(documents.format == 'csr' and documents.has_canonical_format, 'Document rows')
    slab = documents[ids]
    rows = np.repeat(np.arange(len(ids)), np.diff(slab.indptr))
    order = np.argsort(keys)
    cells = np.searchsorted(keys[order], slab.indices)
    candidates = order[cells.clip(max=len(keys) - 1)]
    matched = keys[candidates] == slab.indices
    used = candidates[matched]
    address = P * rows[matched] + groups[used]
    values = slab.data[matched].astype(float) * impacts[used]
    return np.bincount(address, weights=values, minlength=len(ids) * P).reshape(len(ids), P)


def frontier(scores, known, n=100):
    """Stable top n after removing all known examples, including negatives."""
    remaining = scores.copy()
    remaining[known] = 0.
    threshold = np.partition(remaining, -n)[-n]
    check(threshold > 0., 'Not enough background')
    above = np.flatnonzero(remaining > threshold)
    tied = np.flatnonzero(remaining == threshold)[:n-len(above)]
    ids = np.r_[above, tied]
    return ids[np.lexsort((ids, -remaining[ids]))]


def pair_rows(x, grades):
    pos, neg = np.where(grades[:, None] > grades[None, :])
    return 10. * (x[pos] - x[neg])


def train(background, pairs):
    """Background and pairs already share their question's RMS units."""
    check(background.ndim == 3 and background.shape[2] == P and len(pairs) == len(background), 'Shape')
    offsets = background.mean(axis=1, keepdims=True)
    centered = (background - offsets).reshape(-1, P)
    c = (centered.T @ centered) / len(centered)
    ridge = np.trace(c) / P
    informative = [v for v in pairs if len(v)]
    check(ridge > 0. and informative, 'No variation or pairs')
    x = np.vstack(informative)
    weights = np.concatenate([np.full(len(v), 1. / len(v)) for v in informative]) / len(informative)
    margin = x.sum(axis=1)
    g = x.T @ (weights * expit(-margin))
    check(np.isfinite(g).all() and np.linalg.norm(g) > 0., 'No gradient')
    perm = np.random.default_rng(SEED).permutation(P)
    penalty = ridge * np.eye(P)
    scale = np.diag(c) + ridge
    updates = np.stack([np.linalg.solve(c + penalty, g), g / scale, g,
                        np.linalg.solve(c[np.ix_(perm, perm)] + penalty, g)])
    unit = updates / np.linalg.norm(updates, axis=1, keepdims=True)
    cost = np.sqrt(np.sum((unit @ c) * unit, axis=1))
    check(np.isfinite(cost).all() and np.min(cost) > 0., 'No direction cost')
    budget = float(.25 * np.min(cost))
    steps = unit * (budget / cost)[:, None]
    check(np.max(np.linalg.norm(steps, axis=1)) <= .25 + 1.e-12, 'Trust radius')
    # Evaluate the scores themselves, independently of the covariance code.
    raw = background @ steps.T
    replay = np.sqrt(raw.var(axis=1).mean(axis=0))
    np.testing.assert_allclose(replay, budget, rtol=1.e-10, atol=1.e-14)
    initial = float(weights @ np.logaddexp(0., -margin))
    loss = weights @ np.logaddexp(0., -(margin[:, None] + x @ steps.T))
    summary = dict(questions=len(pairs), informative=len(informative), pairs=len(x),
                   ridge=float(ridge), budget=budget, initial=initial)
    stats = {}
    for i, k in enumerate(MODES):
        stats[k] = dict(norm=float(np.linalg.norm(steps[i])), rms=float(replay[i]), loss=float(loss[i]),
                        shift=float(np.sqrt(np.mean(raw[:, :, i].mean(axis=1) ** 2))),
                        projected=float(g @ steps[i]))
    return dict(zip(MODES, steps, strict=True)), dict(summary=summary, modes=stats), c, g


def qualify(deltas):
    refs = ('Hybrid', 'Semantic', 'Plain', 'Diagonal', 'Misaligned')
    check(all(k in deltas for k in refs), 'Controls')
    quality = all(deltas[k]['ndcg']['mean'] >= (.005 if k in refs[:2] else .002)
                  and deltas[k]['ndcg']['ci'][0] > 0. for k in refs)
    recall = all(deltas[k]['recall']['ci'][0] >= -.002 for k in refs)
    return dict(quality=quality, recall=recall, advance=quality and recall)
