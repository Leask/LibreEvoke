"""Label-blind posting budgets and TRAIN-only lexical calibration."""

from collections import Counter
from hashlib import sha256
import re

import numpy as np

from l11_metrics import cut
from l13_data import group
from l2_metrics import delta, describe, evaluate


def identities(markets, fit):
    seen = [set() for _ in range(4)]
    result = {}
    for loc, (queries, rows) in markets.items():
        if not 0 < fit < len(rows):
            raise ValueError('Invalid roles')
        hashes = [sha256(), sha256()]
        for i, (q, (qid, _, items)) in enumerate(zip(queries, rows, strict=True)):
            keys = [[qid], [group(q)], [p for p, _ in items], [g for _, g in items]]
            for bag, key in zip(seen, keys):
                if not bag.isdisjoint(key) or len(key) != len(set(key)):
                    raise ValueError('Repeated identity across TRAIN lists')
                bag.update(key)
            hashes[int(i >= fit)].update(repr(keys).encode() + b'\n')
        result[loc] = [h.hexdigest() for h in hashes]
    return result


def cost(q, d):
    work = np.asarray(q.sign() @ d.getnnz(axis=0).astype(float)).ravel()
    return np.array([d.nnz, work.mean(), np.percentile(work, 95)])


def match(q, d, ceiling, limit=384):
    if not np.all(ceiling > 0):
        raise ValueError('Invalid cost ceiling')
    lo, hi = 0, limit + 1
    while hi - lo > 1:
        k = (hi + lo) // 2
        if np.all(cost(q, cut(d, k)) <= ceiling):
            lo = k
        else:
            hi = k
    if not lo:
        raise ValueError('No feasible document cap')
    violation = None
    if lo < limit:
        violation = (cost(q, cut(d, lo + 1)) / ceiling).tolist()
        if max(violation) <= 1:
            raise ValueError('Unverified frontier')
    return lo, violation


def bag(text, locale):
    runs = re.findall(r'\w+', text.casefold())
    if locale == 'es':
        return Counter(runs)
    if locale != 'jp':
        raise ValueError('Unknown locale')
    return Counter(w[i:i + 2] for w in runs for i in range(max(1, len(w) - 1)))


def lexical(qs, docs, sizes, fit, loc):
    count = int(sizes[:fit].sum())
    df = Counter()
    total = 0
    for doc in docs[:count]:
        terms = bag(doc, loc)
        df.update(terms.keys())
        total += sum(terms.values())
    avg = max(1., total / count)
    values = np.empty(len(docs))
    offset = 0
    for query, length in zip(qs, sizes, strict=True):
        q = bag(query, loc)
        for j in range(offset, offset + length):
            d = bag(docs[j], loc)
            scale = 1.2 * (.25 + .75 * sum(d.values()) / avg)
            values[j] = sum(np.log((1. + count) / (.5 + df[t]))
                            * 2.2 * d[t] / (scale + d[t])
                            for t in sorted(q.keys() & d.keys()))
        offset += length
    if offset != len(docs):
        raise ValueError('Text misalignment')
    return values


def normalized(x, sizes):
    length = np.repeat(sizes, sizes)
    avg = np.add.reduceat(x, np.r_[0, sizes.cumsum()[:-1]]) / sizes
    return (x - np.repeat(avg, sizes)) / np.sqrt(length * sizes.size)


def calibrate(scores, grade, sizes):
    from scipy.optimize import nnls
    from l2_metrics import GAIN

    scale = {}
    for name in ('english', 'matched', 'lexical'):
        scale[name] = float(np.linalg.norm(normalized(scores[name], sizes)))
        if not np.isfinite(scale[name]) or scale[name] <= 0:
            raise ValueError('Uninformative score channel')
    matrix = np.column_stack([normalized(scores[k], sizes) / scale[k]
                              for k in ('matched', 'lexical')])
    weights, _ = nnls(matrix, normalized(GAIN[grade], sizes))
    if weights[0] < 1.e-8:
        raise ValueError('Degenerate semantic coefficient')
    return dict(scale=scale, alpha=float(weights[1] / weights[0]))


def support(y, t, sizes):
    counts = Counter(strict=0, groups=0, both=0, pairs=0, conflict=0, tie=0)
    end = 0
    for n in sizes:
        grade, logits = y[end:end + n], t[end:end + n]
        end += n
        i, j = np.nonzero(grade[:, None] > grade)
        groups = sum(np.ptp(logits[grade == g]) > 0 for g in np.unique(grade))
        counts.update(strict=int(i.size > 0), groups=int(groups),
                      both=int(i.size > 0 and groups > 0), pairs=int(i.size),
                      conflict=int((logits[i] < logits[j]).sum()),
                      tie=int((logits[i] == logits[j]).sum()))
    return dict(counts)


def report(scores, codes, grade, sizes, calibration):
    metrics, raw, resources = {}, {}, {}
    values = scores.copy()
    for model, (q, d) in codes.items():
        values[model], _ = describe(q, d, sizes)
        resources[model] = cost(q, d)
    scales = calibration['scale']
    for k in ('english', 'matched'):
        values[k + '_mix'] = (values[k] / scales[k] + calibration['alpha']
                              * scores['lexical'] / scales['lexical'])
    for name, vector in values.items():
        ndcg, pairs = evaluate(vector, grade, sizes).T
        metrics[name] = [float(ndcg.mean()), float(np.nanmean(pairs))]
        raw[name] = ndcg
    comparisons = {}
    for a, b in [('matched', 'english'), ('matched_mix', 'english_mix'),
                 ('matched_mix', 'matched'), ('matched', 'multi'),
                 ('teacher', 'matched_mix')]:
        z = raw[a] - raw[b]
        comparisons[a + '-' + b] = dict(
            **delta(raw[a], raw[b]), mde=float(2.8 * z.std(ddof=1) / np.sqrt(len(z))))
    ratios = (resources['matched'] / resources['english']).tolist()
    return dict(metrics=metrics, contrasts=comparisons, ratio=ratios,
                cost={k: v.tolist() for k, v in resources.items()},
                support=support(grade, scores['teacher'], sizes))


def gates(loc, fit, dev):
    c = dev['contrasts']
    return dict(locale=loc == 'jp', fit=fit['support']['both'] >= 256,
                dev=dev['support']['both'] >= 128, cost=max(dev['ratio']) <= 1.05,
                sparse=c['matched-english']['mean'] >= -.002,
                hybrid=c['matched_mix-english_mix']['mean'] >= -.002,
                teacher=c['teacher-matched_mix']['mean'] > 0)
