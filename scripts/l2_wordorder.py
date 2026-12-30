"""Lexically invariant intervention and paired TRAIN-only measurements."""

from collections import Counter
import re

import numpy as np

from l1_encode import check
from l13_data import group
from l2_metrics import evaluate

SEED = 23801
COMPACT = ('english', 'multi')


def reverse(text):
    chunks = iter(reversed(re.findall(r'\S+', text)))
    return re.sub(r'\S+', lambda _: next(chunks), text)


def bag(text):
    return Counter(re.findall(r'\w+', text.casefold()))


def intervention(queries):
    changed = [reverse(q) for q in queries]
    for x, y in zip(queries, changed, strict=True):
        check(reverse(y) == x and group(x) == group(y) and bag(x) == bag(y), 'Bag drift')
    return changed


def lexical(qs, titles, sizes):
    docs = [bag(d) for d in titles]
    df = Counter(t for d in docs for t in d)
    avg = max(1., sum(sum(d.values()) for d in docs) / len(docs))
    scores = []
    for q, n in zip(qs, sizes, strict=True):
        query = bag(q)
        for d in docs[len(scores):len(scores) + n]:
            norm = 1.2 * (.25 + .75 * sum(d.values()) / avg)
            scores.append(sum(np.log((1 + len(docs)) / (.5 + df[t])) * 2.2 * d[t] / (norm + d[t])
                              for t in sorted(query.keys() & d.keys())))
    check(len(scores) == len(docs) == sum(sizes), 'Lexical shape')
    return np.asarray(scores, dtype=float)


def interval(d):
    d = np.asarray(d, dtype=float)
    check(d.ndim == 1 and d.size and np.isfinite(d).all(), 'Difference')
    rng = np.random.default_rng(SEED)
    means = np.concatenate([rng.choice(d, (64, len(d))).mean(1) for _ in range(64)])
    return dict(mean=float(d.mean()), ci=np.quantile(means, [.025, .975]).tolist(),
                up=int((d > 0).sum()), down=int((d < 0).sum()))


def decisions(rows):
    teacher = rows['teacher']
    effect = teacher - rows['teacher_rev']
    out = {'teacher_sensitivity': interval(effect)}
    for name in ('blank', 'lexical', *COMPACT):
        out['vs_' + name] = interval(teacher - rows[name])
    for name in COMPACT:
        rev = rows[name + '_rev']
        out['reversed_vs_' + name] = interval(rows['teacher_rev'] - rev)
        out[name + '_sensitivity'] = interval(rows[name] - rev)
        out[name + '_interaction'] = interval(effect - (rows[name] - rev))
    passed = all(out['vs_' + k]['ci'][0] > 0 for k in ('blank', 'lexical', *COMPACT))
    source = passed and all(out['vs_' + k]['mean'] >= .005 for k in COMPACT)
    effects = [out[k + '_interaction'] for k in COMPACT]
    order = (source and out['teacher_sensitivity']['ci'][0] > 0
             and all(v['mean'] > .002 and v['ci'][0] > 0 for v in effects))
    return dict(teacher_source=source, order_candidate=order), out


def assess(scores, grades, sizes, same):
    table, rows, pairs, drift = {}, {}, {}, {}
    for name, z in scores.items():
        check(np.std(z) > 0, 'Collapsed ' + name)
        ndcg, acc = evaluate(z, grades, sizes).T
        mask = np.isfinite(acc)
        check(mask.any(), 'No graded contrast')
        rows[name] = ndcg
        pairs[name] = acc[mask]
        table[name] = dict(ndcg=float(ndcg.mean()), strict=float(acc[mask].mean()))
    for name in ('teacher', *COMPACT):
        d = rows[name][same] - rows[name + '_rev'][same]
        x = (scores[name] - scores[name + '_rev'])[np.repeat(same, sizes)]
        drift[name] = dict(max_score=float(np.max(np.abs(x), initial=0)),
                           changed=int(np.count_nonzero(d)))
    summary, changes = decisions(rows)
    _, strict = decisions(pairs)
    return dict(summary=summary, changes=changes, strict_changes=strict, scores=table,
                informative=int(mask.sum()), unchanged=int(same.sum()), drift=drift,
                no_positive=int((np.maximum.reduceat(grades, np.r_[0, sizes.cumsum()[:-1]]) == 0).sum()))
