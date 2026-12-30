"""Assign rank credit to contestable postings, never change a served score."""

from collections import Counter

import numpy as np

from l1_encode import check
from l11_metrics import cut

SEED = 26801
DISCOUNT = 1. / np.log2(2. + np.arange(10))
METHODS = ('Rank', 'Shuffle', 'Grade')


def budgets(d, protected=32, quota=96):
    check(d.format == 'csr' and d.has_canonical_format and (d.data > 0).all(), 'Document order')
    check(0 < protected < quota, 'Budget')
    v = d.shape[1]
    total = np.bincount(d.indices, minlength=v)
    floor = np.bincount(cut(d, protected).indices, minlength=v)
    cap = np.bincount(cut(d, quota).indices, minlength=v)
    check(((floor <= cap) & (cap <= total)).all(), 'Budget order')
    return np.stack([floor, cap, total])


def frontier(scores):
    check(scores.ndim == 1 and np.isfinite(scores).all() and scores.min() >= 0., 'Scores')
    k = min(len(scores), 11)
    boundary = np.partition(scores, -k)[-k]
    return np.flatnonzero((scores > 0.) & (scores >= boundary))


def gains(scores, y):
    # A two-column gain matrix lets real and shuffled labels share the same ties.
    order = np.argsort(-scores)
    out = np.zeros(y.shape[1])
    a = 0
    while a < min(10, len(order)) and scores[order[a]] > 0.:
        b = a + 1
        while b < len(order) and scores[order[b]] == scores[order[a]]:
            b += 1
        out += DISCOUNT[a:b].sum() * y[order[a:b]].mean(0)
        a = b
    return out


def explicit(scores, idx, y):
    ordered = np.sort(scores)[::-1]
    result = np.zeros(y.shape[1])
    for i, value in zip(idx, y, strict=True):
        s = scores[i]
        if s <= 0. or s < ordered[min(9, len(ordered) - 1)]:
            continue
        ranks = np.flatnonzero(ordered == s)
        result += value * DISCOUNT[ranks[ranks < 10]].sum() / len(ranks)
    return result


def differences(scores, idx, labels, replacement, verify):
    check(len(idx) == len(set(idx)) and len(idx) == len(replacement), 'Labels')
    check((replacement >= 0.).all() and (replacement <= scores[idx]).all(), 'Intervention')
    best = np.sort(labels, axis=0)[::-1][:10]
    ideal = np.maximum(1., DISCOUNT[:len(best)] @ best)
    pool = frontier(scores)
    lookup = {k: i for i, k in enumerate(pool)}
    positions = np.array([lookup.get(i, -1) for i in idx], dtype=int)
    sub = scores[pool]
    y = np.zeros((len(sub), labels.shape[1]))
    keep = positions >= 0
    y[positions[keep]] = labels[keep]
    before = gains(sub, y)
    if verify:
        np.testing.assert_allclose(before, explicit(scores, idx, labels), atol=1.e-12, rtol=0.)
    change = np.zeros_like(labels, dtype=float)
    audited = 0
    for r, loc in enumerate(positions):
        if loc < 0 or sub[loc] == replacement[r]:
            continue
        saved, sub[loc] = sub[loc], replacement[r]
        after = gains(sub, y)
        sub[loc] = saved
        if verify:
            independent = scores.copy()
            independent[idx[r]] = replacement[r]
            np.testing.assert_allclose(after, explicit(independent, idx, labels), atol=1.e-12, rtol=0.)
            audited += 1
        change[r] = (before - after) / ideal
    change[np.abs(change) < 1.e-12] = 0.
    return change, audited


def intersections(question, row, columns):
    # Column ordering of the dot product must agree with the sparse corpus scan.
    keys, ix, iy = np.intersect1d(question.indices, row.indices, assume_unique=True, return_indices=True)
    value = question.data[ix].astype(float) * row.data[iy].astype(float)
    semantic = row.indices < columns
    order = np.lexsort((row.indices[semantic], -row.data[semantic]))
    rank = np.full(row.nnz, -1)
    rank[order] = np.arange(1, len(order) + 1)
    return keys, rank[iy], value


def targets(q, d, scores, judgments, choice, seed, verify=False):
    idx = np.array([i for i, _ in judgments], dtype=int)
    labels = np.array([g - 1. for _, g in judgments])
    y = np.column_stack([labels, np.random.default_rng(seed).permutation(labels)])
    replace, events = [], []
    for j, doc in enumerate(idx):
        keys, rank, x = intersections(q, d[doc:doc + 1], len(choice))
        variable = np.zeros(len(keys), bool)
        outside = rank > 32
        variable[outside] = choice[keys[outside]]
        s = sum(x, 0.)
        check(abs(s - scores[doc]) < 1.e-11, 'Decomposition')
        replace.append(sum(x[~variable], 0.) if variable.any() else scores[doc])
        if variable.any():
            u = x[variable]
            events.append((j, keys[variable], rank[variable], u / u.sum()))
    change, audited = differences(scores, idx, y, np.asarray(replace), verify)
    result = []
    for j, keys, rank, shares in events:
        reward = np.r_[np.maximum(0., change[j]), labels[j]]
        if reward.any():
            rows = shares[:, None] * reward[None, :]
            np.testing.assert_allclose(rows.sum(0), reward, atol=1.e-12, rtol=0.)
            for k, pos, item in zip(keys, rank, rows, strict=True):
                result.append((int(idx[j]), int(k), int(pos), *item))
    n = Counter(audited=audited, judged=len(idx), contestable=len(events))
    sign = change[:, 0]
    for label, a in zip(('positive', 'negative', 'zero'), (sign > 0., sign < 0., sign == 0.), strict=True):
        n[label] = int(a.sum())
    return result, n


def pack(rows, n_docs, width):
    raw = np.asarray(rows, dtype=float)
    check(raw.ndim == 2 and raw.shape[1] == 7 and np.isfinite(raw).all(), 'Empty or nonfinite targets')
    i, d, k, rank = raw[:, :4].astype('i8').T
    check((d >= 0).all() and (d < n_docs).all() and (k >= 0).all() and (k < width).all(), 'Identity')
    index, first, inv = np.unique(d * width + k, return_index=True, return_inverse=True)
    check(np.array_equal(rank, rank[first][inv]), 'Posting ranks')
    joined = np.column_stack([np.bincount(inv, weights=v) for v in raw[:, 4:].T])
    payload = dict(doc=index // width, key=index % width, rank=rank[first], credit=joined)
    stats = {}
    for j, name in enumerate(METHODS):
        col = joined[:, j]
        mass = col.sum()
        totals = np.bincount(i, weights=raw[:, j + 4])
        check(np.isclose(totals.sum(), mass), 'Lost credit')
        mask = col > 0.
        stats[name] = dict(mass=float(mass), questions=int((totals > 0.).sum()), postings=int(mask.sum()),
                           effective=float(mass ** 2 / (totals @ totals)) if mass else 0.,
                           keys=int(np.unique(payload['key'][mask]).size),
                           docs=int(np.unique(payload['doc'][mask]).size),
                           lost=float(col[payload['rank'] > 96].sum() / mass) if mass else 0.)
    return payload, stats


def evidence(q, base, labels, n_semantic=32768):
    check(q.shape[0] == len(labels) and q.shape[1] == base.shape[1], 'Shape')
    d = base.tocsr()
    check(d.has_canonical_format and q.has_canonical_format, 'Sorted inputs')
    floor, cap, total = budgets(d[:, :n_semantic])
    choose = (floor < cap) & (cap < total)
    events, stats = [], Counter()
    invert = base.T.tocsr().astype(float)
    for a in range(0, len(labels), 16):
        scores = (q[a:a + 16].astype(float) @ invert).toarray()
        for j, row in enumerate(scores):
            i = a + j
            result, counts = targets(q[i:i + 1], d, row, labels[i], choose, SEED + i, verify=i < 32)
            stats.update(counts)
            events.extend((i, *item) for item in result)
        if a + len(scores) in (32, 256, len(labels)):
            print('Checked FIT', a + len(scores), flush=True)
    payload, arms = pack(events, d.shape[0], n_semantic)
    m = arms['Rank']
    ready = (m['questions'] >= 384 and m['effective'] >= 128 and m['keys'] >= 512 and m['lost'] >= .05
             and all(v['mass'] > 0. for v in arms.values()))
    kept = int(base.nnz - total.sum() + cap.sum())
    width = d.shape[1]
    tiles = (d.shape[0] + 16383) // 16384
    storage = dict(postings=kept, flat_bytes=kept * 6 + (width + 1) * 4,
                   tiled_bytes=kept * 4 + width * (tiles + 1) * 4)
    summary = dict(ready=ready, contestable_keys=int(choose.sum()), protected=int(floor.sum()),
                   semantic=int(cap.sum()), original=int(total.sum()), **dict(stats))
    return payload, dict(arms=arms, summary=summary, storage=storage)
