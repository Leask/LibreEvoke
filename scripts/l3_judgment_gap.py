"""One latent positive per FIT topic: exact paired sensitivity, not new labels."""

import numpy as np

from l3_attribution import clustered, interval
from l3_frontier import Topic


EPS = 1.e-12
PAIRS = (('WeMM', 'Token'), ('WeMM_BM25', 'Hybrid'))
METRICS = ('ndcg10', 'recall100')
DISCOUNT = np.r_[0., np.cumsum(1. / np.log2(np.arange(2., 12.)))]


def weights(scores, *, sparse):
    """Raw credit per original ID. Include all members of the last tie."""
    if (scores.ndim != 1 or not scores.size or scores.dtype != np.float64
            or not np.isfinite(scores).all() or (sparse and scores.min() < 0.)):
        raise ValueError('Bad score row')
    cut = max(0, scores.size - 100)
    mask = scores >= np.partition(scores, cut)[cut]
    if sparse:
        mask &= scores > 0.
    head = scores[mask]
    _, inverse, sizes = np.unique(head, return_inverse=True, return_counts=True)
    above = head.size - sizes.cumsum()
    end = above + sizes
    raw = np.zeros((2, scores.size))
    raw[0, mask] = ((DISCOUNT[end.clip(max=10)] - DISCOUNT[above.clip(max=10)]) / sizes)[inverse]
    raw[1, mask] = ((end.clip(max=100) - above.clip(max=100)) / sizes)[inverse]
    return raw


def bounds(dense, sparse, truth):
    """Return both original arm scores and per-metric paired intervals."""
    ids, grades, chosen = truth
    if (dense.shape != sparse.shape or ids.ndim != 1 or ids.dtype.kind not in 'iu'
            or grades.shape != ids.shape or set(grades) != {1, 3} or np.any(chosen)
            or len(np.unique(ids)) != len(ids) or ids.min() < 0 or ids.max() >= dense.size):
        raise ValueError('Bad binary FIT topic')
    left = weights(dense, sparse=False)
    right = weights(sparse, sparse=True)
    pos = ids[grades == 3]
    sums = np.stack([arm[:, pos].sum(axis=1) for arm in (left, right)])
    original = sums / [DISCOUNT[min(10, pos.size)], pos.size]
    observed = original[0] - original[1]
    unknown = np.ones(dense.size, dtype=bool)
    unknown[ids] = False
    delta = (left - right)[:, unknown]
    supported = ((left > 0.) | (right > 0.))[:, unknown]
    lo = hi = observed
    if delta.shape[1]:
        # The *same* ID enters both arms, even when one returns no hits.
        num = sums[0] - sums[1]
        denom = [DISCOUNT[min(10, pos.size + 1)], pos.size + 1]
        lo = np.minimum(observed, (num + delta.min(axis=1)) / denom)
        hi = np.maximum(observed, (num + delta.max(axis=1)) / denom)
    return (original, np.stack([lo, observed, hi], axis=1),
            np.stack([supported.sum(axis=1), (delta != 0.).sum(axis=1),
                      (~supported).any(axis=1)], axis=1))


def erase(panel):
    """Fewest separate topics needed to eliminate the observed mean lead."""
    mean = panel[:, 1].mean()
    if abs(mean) <= EPS:
        return 0
    sign = np.sign(mean)
    worst = panel[:, 0 if sign > 0. else 2]
    edits = sign * (panel[:, 1] - worst)
    loss = np.sort(edits)[::-1].cumsum() / len(panel)
    enough = np.flatnonzero(abs(mean) - loss <= EPS)
    return int(enough[0] + 1) if enough.size else None


def summarize(rows, groups, draws):
    panels, counts = map(np.stack, zip(*rows, strict=True))
    result = {}
    for i, metric in enumerate(METRICS):
        panel = panels[:, i]
        samples = clustered(panel, groups, draws)
        result[metric] = {
            key: dict(mean=float(panel[:, j].mean()), ci=interval(samples[:, j]))
            for j, key in enumerate(('minimum', 'observed', 'maximum'))}
        total, differential, outside = counts[:, i].sum(axis=0)
        result[metric].update(erase_topics=erase(panel), unjudged_in_cut=int(total),
                              unequal_credit=int(differential), topics_with_outside=int(outside))
    return result


def replay(prepared):
    """Only for j3002.prepare(score_pin) after the independent parent audit."""
    q, token, post, truth, cosines, slots, _, _, tables, visits, scale, groups, draws = prepared
    if (not len(groups) or not np.isfinite(scale) or scale <= 0. or len(truth) != len(groups)
            or q.shape != token.shape or q.shape != (len(groups), post.shape[0])
            or cosines.ndim != 2 or cosines.shape[0] != len(groups)
            or not slots.size or slots.shape != (post.shape[1],)
            or slots.dtype.kind not in 'iu' or slots.min() < 0 or slots.max() >= cosines.shape[1]):
        raise ValueError('Parent layout')
    np.testing.assert_array_equal(q.indptr, token.indptr)
    np.testing.assert_array_equal(q.indices, token.indices)
    rows = {pair: [] for pair in PAIRS}
    for i, gold in enumerate(truth):
        a, b = q.indptr[i:i + 2]
        if b - a < 64:
            raise ValueError('Short query')
        np.testing.assert_array_equal(q.data[a + 64:b], token.data[a + 64:b])
        topic = Topic(post[q.indices[a:b]], q.data[a:b], token.data[a:a + 64], *gold[:2])
        if topic.postings.nnz != visits[i]:
            raise ValueError('Posting work')
        dense = cosines[i, slots]
        systems = dict(WeMM=dense, WeMM_BM25=dense + scale * topic.lex,
                       Token=topic.old, Hybrid=topic.scores(topic.base))
        for pair in PAIRS:
            left, right = pair
            original, panel, counts = bounds(systems[left], systems[right], gold)
            expected = np.stack([tables[key][i, :2] for key in pair])
            np.testing.assert_allclose(original, expected, atol=EPS, rtol=0., equal_nan=False)
            rows[pair].append((panel, counts))
    return {f'{a}_minus_{b}': summarize(data, groups, draws) for (a, b), data in rows.items()}
