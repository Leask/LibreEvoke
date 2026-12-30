"""Replay paired lexical margins using a frozen reference corpus."""

from collections import Counter
import re

import numpy as np

from l1_encode import check
from l1211_separate import evidence
from l1264_lexreplay import CHANNELS, grams
from l1292_rolerank import ARMS

FIELDS = ('wins', 'net', 'private', 'repairs', 'loss')
PILOT = 16


def tokens(s, channel):
    check(channel in CHANNELS, 'Channel')
    return Counter(re.findall(r'\w+', (s if channel == 'word' else grams(s)).casefold()))


def index(titles, channel):
    df, length = Counter(), 0
    for title in titles:
        bag = tokens(title, channel)
        df.update(bag.keys())
        length += sum(bag.values())
    n = len(titles)
    check(n > 0, 'Empty index')
    return n, df, max(length / n, 1.)


def score(query, doc, ref):
    n, df, avg = ref
    scale = 1.2 * (.25 + .75 * sum(doc.values()) / avg)
    total, unseen = 0., 0
    for t in sorted(query.keys() & doc.keys()):
        unseen += int(df[t] == 0)
        idf = np.log((1. + n) / (.5 + df[t]))
        tf = np.float32(doc[t])
        sat = float(tf * np.float32(2.2)) / (float(tf) + scale)
        total += float(np.float32(idf)) * float(np.float32(sat))
    return total, unseen


def paired(questions, titles, channel, ref):
    check(len(titles) == 5 * len(questions) and len(questions) % 2 == 0, 'Episodes')
    out = []
    for i, query in enumerate(questions):
        q = tokens(query, channel)
        start = i // 2 * 10
        other = start + 2 + 4 * (i % 2)
        out.append([[score(q, tokens(titles[j + k], channel), ref) for k in (0, 1)]
                    for j in (start, other, other + 2)])
    return np.asarray(out)


def lexical(questions, docs, lengths, prior, qs, titles):
    check(sum(lengths) == len(docs) and len(lengths) == len(questions), 'Reference')
    values = []
    for column, channel in enumerate(CHANNELS):
        ref = index(docs, channel)
        start = 0
        for question, n in zip(questions, lengths, strict=True):
            q = tokens(question, channel)
            for j in range(start, start + n):
                s, u = score(q, tokens(docs[j], channel), ref)
                check(u == 0 and abs(prior[j, column] - s) < 1.e-10, 'Frozen lexical scores')
            start += n
        values.append(paired(qs, titles, channel, ref))
    return np.stack(values, axis=0)


def semantic(data, frozen):
    w, _, private, target = evidence(data)
    z = np.concatenate([target[:, None], private], axis=1)
    direction = np.column_stack([data['target'], -data['target']]).ravel()
    signs = np.column_stack([direction, data['labels']])
    rows = []
    for k in ARMS:
        after = w + frozen['step_' + k][:len(w)]
        m = (after[:, None] * z).sum(-1) * signs
        check(np.array_equal(m[:, 0], frozen['margin_' + k][:len(w)]), 'Semantic replay')
        rows.append(m)
    return np.stack(rows, axis=-1), signs


def summarize(m):
    check(m.ndim == 3 and m.shape[1:] == (3, len(ARMS)) and len(m) % 2 == 0, 'Shape')
    check(np.isfinite(m).all(), 'Finite')
    correct, wrong = (m > 0.).astype(float), (m < 0.).astype(float)

    def fair(x):
        p = .5 * (x[:, :, :1] + x[:, :, -1:])
        return np.concatenate([x, p], axis=2)

    c, w = fair(correct), fair(wrong)
    dual = c[::2, 0] * c[1::2, 0]
    miss = w[::2, 0] * w[1::2, 0]
    base = dual[:, [ARMS.index('base')]]
    totals = np.stack([dual.sum(0), (dual - miss).sum(0), c[:, 1:].sum((0, 1)),
                       (dual * (1. - base)).sum(0), (base * (1. - dual)).sum(0)], axis=1)
    check(np.allclose(totals[:, 0], base.sum() + totals[:, 3] - totals[:, 4]), 'Dual accounting')
    return {k: dict(zip(FIELDS, v.tolist(), strict=True))
            for k, v in zip((*ARMS, 'fair'), totals, strict=True)}


def evaluate(s, signs, lex, scales):
    result = []
    for c, channel in enumerate(CHANNELS):
        gap = (lex[c, :, :, 0, 0] - lex[c, :, :, 1, 0]) * signs
        tied = int((gap[:, 0] == 0.).reshape(-1, 2).any(1).sum())
        for side in (0, 1):
            stats = summarize(s + scales[side, c] * gap[:, :, None])
            dd = stats['dd']
            good = all(dd[k] > v[k] for a, v in stats.items() if a != 'dd' for k in ('wins', 'net'))
            kept = all(dd['private'] >= stats[a]['private'] for a in ('base', 'raw'))
            result.append(dict(channel=channel, side=side, learned=stats, tied=tied,
                               unseen=int(lex[c, :, :, :, 1].sum()), passed=good and kept))
    return result
