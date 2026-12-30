"""Replay fixed semantic actions with independent lexical scores."""

from collections import Counter
import re

import numpy as np

from l1_encode import check
from l11_metrics import lexical
from l1246_intervene import lists, metrics
from l1248_halfcross import PILOT
from l1251_farvote import ARMS as ORIGINAL, screen

CHANNELS = ('word', 'pair')
METHODS = ('human', 'base', 'raw', 'reverse', 'native_far')
ARMS = tuple(c + '_' + m for c in CHANNELS for m in METHODS)
FIELDS = ('pair', 'head')
PICK = [ORIGINAL.index(k) for k in METHODS]


def grams(text):
    runs = re.findall(r'\w+', text.casefold())
    return ' '.join(t[i:i + 2] for t in runs for i in range(max(len(t) - 1, 1)))


def bm25(qs, titles, lengths, channel):
    def convert(texts):
        return [dict(text=t if channel == 'word' else grams(t)) for t in texts]

    check(len(qs) == len(lengths) and sum(lengths) == len(titles), 'Text coverage')
    check(channel in CHANNELS, 'Channel')
    q, d = convert(qs), convert(titles)
    u, v = lexical(q, d)
    ix = np.repeat(np.arange(len(q)), lengths)
    scores = np.asarray(u.astype(float)[ix].multiply(v.astype(float)).sum(axis=1)).ravel()
    # Scalar reference for all query/title matches, independent of CSR vocabulary.
    def words(row):
        return Counter(re.findall(r'\w+', row['text'].casefold()))

    tokens = [words(row) for row in q]
    df = Counter()
    total = 0
    for row in d:
        bag = words(row)
        df.update(bag.keys())
        total += sum(bag.values())
    avg = max(total / len(d), 1.)
    for i, row in enumerate(d):
        bag = words(row)
        scale = 1.2 * (.25 + .75 * sum(bag.values()) / avg)
        expected = 0.
        for t in tokens[ix[i]].keys() & bag.keys():
            idf = np.log((1. + len(d)) / (.5 + df[t]))
            tf = np.float32(bag[t])
            sat = float(tf * np.float32(2.2)) / (float(tf) + scale)
            expected += float(np.float32(idf)) * float(np.float32(sat))
        check(abs(expected - scores[i]) < 1.e-10, 'BM25 reference')
    return scores


def calibrate(rows, lexical_scores):
    accum = np.zeros((2, 3))
    offset = 0
    for r, (docs, _) in enumerate(lists(rows)):
        end = offset + len(docs)
        z = np.column_stack([docs @ rows['qw'][r].astype(float), lexical_scores[offset:end]])
        for side in range(2):
            accum[side] += z[side::2].var(axis=0)
        offset = end
    check(offset == len(lexical_scores) and (accum > 0.).all(), 'Calibration')
    return np.sqrt(accum[:, :1] / accum[:, 1:])


def attribute(g, lex, scores):
    i, j = np.where(g[:, None] > g[None, :])
    signs = np.sign(lex[i] - lex[j])
    good = scores[i] > scores[j]
    repairs = good[:, 0] & ~good[:, 1]
    losses = ~good[:, 0] & good[:, 1]
    bins = np.stack([signs == 0., signs > 0., signs < 0.]).astype('i8')
    counts = bins @ np.stack([np.ones(len(i), dtype=bool), repairs, losses], axis=1)
    share = (counts[:, 1] - counts[:, 2]) / max(1, len(i))
    return counts, share


def row(docs, g, w, steps, old, lex, scale):
    held, counts, shares = [], [], []
    for side in range(2):
        ix = slice(1 - side, None, 2)
        sem = docs[ix] @ (w + steps[side]).T
        check(np.allclose(metrics(sem, g[ix]), old[side, :, 2:], rtol=0., atol=1.e-12), 'Semantic replay')
        vals, cnt, part = [], [], []
        for j in range(len(CHANNELS)):
            score = sem[:, PICK] + lex[ix, j, None] * scale[side, j]
            metric = metrics(score, g[ix])
            nums, delta = attribute(g[ix], lex[ix, j], score)
            check(abs(delta.sum() - (metric[0, 0] - metric[1, 0])) < 1.e-12, 'Partition')
            vals.append(metric)
            cnt.append(nums)
            part.append(delta)
        held.append(vals)
        counts.append(cnt)
        shares.append(part)
    return dict(values=held, counts=counts, shares=shares)


def evaluate(data, lex, scale, steps, old, n):
    rows, start = [], 0
    for r, (docs, g) in enumerate(lists(data)):
        end = start + len(docs)
        rows.append(row(docs, g, data['qw'][r].astype(float), steps[r], old[r], lex[start:end], scale))
        start = end
    check(len(rows) == n, 'Rows')
    saved = {k: np.array([v[k] for v in rows]) for k in rows[0]}
    saved.update(lex=lex[:start], scale=scale)
    values = saved['values']
    diff = (values - values[:, :, :, 1:2]).mean(1)
    learned = {k: dict(zip(FIELDS, a.tolist(), strict=True))
               for k, a in zip(ARMS, diff.mean(0).reshape(-1, 2), strict=True)}
    tests = [screen(cell[:, :1] - cell[:, 1:]) for cell in diff.transpose(1, 0, 2, 3)]
    shares = saved['shares'].mean((0, 1))
    return dict(learned=learned, tests=tests, scale=scale.tolist(), shares=shares.tolist(),
                counts=saved['counts'].sum((0, 1)).tolist(), beyond=bool((shares[:, 1:].sum(1) > 0.).all()),
                passed=all(t['passed'] for t in tests)), saved
