"""Graded full-corpus readout and independent exhaustive cross-check."""

import numpy as np

from l1_encode import check
from l2_answer_prior import HEADS, SEED

NAMES = ('Hybrid', 'Semantic', 'Lexical', *HEADS, 'Thin', 'ThinRelative')
FIELDS = ('ndcg', 'recall', 'coverage', 'judged', 'without_chosen', 'strict')
WEIGHT = 1. / np.log2(np.arange(10) + 2.)
CUM = np.r_[0., WEIGHT.cumsum()]


def ideal(gain):
    top = -np.sort(-gain, axis=0)[:10]
    return WEIGHT[:len(top)] @ top


def credited(scores, positions, gains):
    """Expected contribution of each judged hit inside the positive top 100."""
    at = scores[positions]
    if len(scores) > 100:
        floor = np.partition(scores, -100)[-100]
        top = np.sort(scores[(scores >= floor) & (scores > 0.)])
    else:
        top = np.sort(scores[scores > 0.])
    left = len(top) - np.searchsorted(top, at, side='right')
    right = len(top) - np.searchsorted(top, at, side='left')
    mass = 1. / np.maximum(1, right - left)
    discount = (CUM[right.clip(max=10)] - CUM[left.clip(max=10)]) * mass
    recall = (right.clip(max=100) - left.clip(max=100)) * mass
    extent = (right.clip(max=10) - left.clip(max=10)) * mass
    return discount @ gains, recall @ (gains[:, 0] >= 2), extent.sum()


def metrics(scores, idx, grade, chosen):
    check(len(idx) and len(idx) == len(set(idx)) and np.isfinite(scores).all() and scores.min() >= 0.,
          'Readout')
    gain = grade.astype(float) - 1.
    gains = np.column_stack((gain, gain * ~chosen))
    norm = np.maximum(1., ideal(gains))
    dcg, hits, cover = credited(scores, idx, gains)
    local = scores[idx]
    judged, _, _ = credited(local, np.arange(len(idx)), gains)
    hi, lo = np.where(grade[:, None] > grade[None, :])
    strict = .5 + .5 * np.sign(local[hi] - local[lo]).mean() if len(hi) else -1.
    return np.array([dcg[0] / norm[0], hits / max(1, (grade >= 3).sum()), cover / 10.,
                     judged[0] / norm[0], dcg[1] / norm[1], strict])


def reference(scores, idx, grade, chosen):
    """Full sort, direct rank intervals, and explicit pair enumeration."""
    y = np.array(grade, dtype=int) - 1
    count = int((y >= 2).sum())
    ideal_all = sum(g / np.log2(r + 2.) for r, g in enumerate(sorted(y, reverse=True)[:10]))
    ideal_filtered = sum(g / np.log2(r + 2.) for r, g in enumerate(sorted(y[~chosen], reverse=True)[:10]))
    ordered = np.sort(scores)[::-1]
    small = np.sort(scores[idx])[::-1]
    out = np.zeros(6)
    total, exact = 0, 0.
    for i, d in enumerate(idx):
        for j, other in enumerate(idx):
            if y[i] > y[j]:
                total += 1
                exact += .5 if scores[d] == scores[other] else float(scores[d] > scores[other])
        if scores[d] <= 0.:
            continue
        for ranking, column in [(ordered, 0), (small, 3)]:
            matches = np.flatnonzero(ranking == scores[d])
            first, end = int(matches[0]), int(matches[-1]) + 1
            dcg = sum(y[i] / np.log2(rank + 2.) for rank in range(first, min(end, 10))) / len(matches)
            out[column] += dcg / max(1., ideal_all)
            if column == 0:
                if not chosen[i]:
                    out[4] += dcg / max(1., ideal_filtered)
                out[2] += (matches < 10).mean() / 10.
                if y[i] >= 2:
                    out[1] += (matches < 100).mean() / count
    out[5] = exact / total if total else -1.
    return out


def summarize(table, cost):
    n = len(table['Hybrid'])
    draws = np.random.default_rng(SEED).integers(n, size=(4096, n))
    means, differences = {}, {}
    for name in NAMES:
        x = table[name]
        check(x.shape == (n, len(FIELDS)) and np.isfinite(x).all(), 'Table')
        check(np.array_equal(x[:, -1] >= 0., table['Hybrid'][:, -1] >= 0.), 'Strict mask')
        avg = x.mean(0)
        avg[-1] = x[x[:, -1] >= 0., -1].mean()
        means[name] = dict(zip(FIELDS, avg.tolist(), strict=True))
        if name == 'Relative':
            continue
        gap = table['Relative'] - x
        differences[name] = {}
        for j, field in enumerate(FIELDS):
            valid = x[:, j] >= 0.
            raw = gap[:, j]
            if not valid.all():
                # Same paired draws, restricted to strict questions per replicate.
                sample = (raw * valid)[draws].sum(1) / valid[draws].sum(1)
            else:
                sample = raw[draws].mean(1)
            differences[name][field] = dict(mean=float(raw[valid].mean()),
                                             ci=np.quantile(sample, [.025, .975]).tolist(),
                                             better=int((raw[valid] > 1.e-9).sum()),
                                             worse=int((raw[valid] < -1.e-9).sum()))

    def beats(key, delta):
        result = differences[key]['ndcg']
        return result['mean'] >= delta and result['ci'][0] > 0.

    anchors = ('Hybrid', 'Semantic')
    main = all(beats(k, .005) for k in anchors)
    controls = all(beats(k, .002) for k in ('Length', 'Shuffle'))
    recall = all(differences[k]['recall']['ci'][0] >= -.002 for k in anchors)
    work = cost['Relative'] == cost['Hybrid']
    decision = dict(n=n, strict=int((table['Hybrid'][:, -1] >= 0.).sum()),
                    main=main, controls=controls, recall=recall, support=work,
                    offset=beats('Blind', .002), advance=main and controls and recall and work)
    return dict(summary=decision, means=means, difference=differences, cost=cost)
