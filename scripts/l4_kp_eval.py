"""Keep decisions on TRAIN fit. Report full retrieval, not pool reranking."""

from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np

from l4_argkp import members, records, switches
from l4_kp_encode import data, parent
from l4_run import ROOT, check, save
from l4_score import LEX, encoded, lexical, ranks, semantic, stats, traverse


def collection(dev):
    library, all_rows = data()
    source = ROOT / 'runs/g01/done'
    args = members(records(source, 'arguments_train.csv'), 'arg_id', 'argument')
    for doc, (text, topic, side) in zip(library, args.values(), strict=True):
        check(doc['text'] == text, 'Document metadata')
        doc.update(topic=topic, side=side)
    which = [i for i, doc in enumerate(library) if dev or not doc['dev']]
    index = {d: i for i, d in enumerate(which)}
    rows, order = [], []
    for i, item in enumerate(all_rows):
        if item['dev'] != dev:
            continue
        remap = {k: [index[d] for d in item[k]] for k in ('positive', 'negative')}
        rows.append(dict(item, **remap))
        order.append(i)
    return library, all_rows, which, order, rows


def load(pins, dev=False):
    bank, _, _ = parent(*pins[:2], 'bank')
    queries, _, _ = parent(*pins[2:], 'allq')
    lib, panel, idx, order, rows = collection(dev)
    d = encoded(bank, 'document', [r['text'] for r in lib])
    q = encoded(queries, 'query', [r['query'] for r in panel])
    docs = [lib[i] for i in idx]
    return (docs, rows, {k: a[order] for k, a in q.items()},
            {k: a[idx] for k, a in d.items()})


def measure(scores, rows):
    items = [dict(marks={d: dict(labels=[1]) for d in r['positive']}) for r in rows]
    return ranks(scores, items)


def frozen(docs, rows, q, d):
    lex, wl = traverse(*lexical([r['query'] for r in rows], [r['text'] for r in docs]))
    dot, ws = traverse(semantic(q), semantic(d))
    return dict(bm25=lex, sae=dot, F=dot + LEX * lex), wl, ws


def switches_won(scores, rows):
    values = []
    for i, j, a, b in switches(rows):
        x = scores[i, a, None] - scores[i, b][None, :]
        y = scores[j, b][None, :] - scores[j, a, None]
        values.append([((x > 0) & (y > 0)).mean(), ((x < 0) & (y < 0)).mean(),
                       ((x + y) > 0).mean(), ((x == 0) | (y == 0)).mean()])
    return np.mean(values, axis=0).tolist() if values else None


def accounting(rows, n):
    sides = defaultdict(set)
    positive = set()
    for r in rows:
        positive.update(r['positive'])
        for j in r['positive'] + r['negative']:
            sides[j].add((r['topic'], r['side']))
    check(len(sides) <= n and all(len(s) == 1 for s in sides.values()),
          'Inconsistent document sides')
    return positive, sides


def composition(scores, rows, sides, positive):
    total = Counter()
    for row, r in zip(scores, rows, strict=True):
        for j in np.argsort(-row, kind='stable')[:10]:
            if j in r['positive']:
                tag = 'positive'
            elif j in r['negative']:
                tag = 'low_other_high' if j in positive else 'low'
            elif (r['topic'], r['side']) in sides.get(j, set()):
                tag = 'unjudged_same'
            elif (r['topic'], -r['side']) in sides.get(j, set()):
                tag = 'unjudged_reverse'
            elif j not in sides:
                tag = 'unobserved_topic'
            else:
                tag = 'unjudged_other'
            total[tag] += 1
    return dict(total)


def live(table, i, wide=False):
    k, v = ('wide', 'impact') if wide else ('keys', 'weights')
    return {int(key): float(w) for key, w in zip(table[k][i], table[v][i], strict=True) if w}


def gaps(scores, rows, q, d):
    counts = Counter()
    for i, r in enumerate(rows):
        old = np.argsort(-scores[i], kind='stable').argsort()
        low = min(r['negative'], key=old.__getitem__)
        missing = [j for j in r['positive'] if old[j] >= 10 and old[j] > old[low]]
        if not missing:
            continue
        high = min(missing, key=old.__getitem__)
        counts['errors'] += 1
        counts['low_in_ten'] += int(old[low] < 10)
        a, x, y = live(q, i), live(d, high), live(d, low)
        counts['no_match'] += int(not (a.keys() & x.keys()))
        counts['identical'] += int(all(x.get(k, 0) == y.get(k, 0) for k in a))
        counts['dominated'] += int(all(x.get(k, 0) <= y.get(k, 0) for k in a))
        unique = a.keys() & x.keys() - y.keys()
        counts['unique'] += int(bool(unique))
        if unique:
            continue
        aq, xw, yw = live(q, i, True), live(d, high, True), live(d, low, True)
        counts['extra_q'] += int(bool(aq.keys() & x.keys() - y.keys()))
        counts['extra_d'] += int(bool(a.keys() & xw.keys() - yw.keys()))
        counts['extra_both'] += int(bool(aq.keys() & xw.keys() - yw.keys()))
    return dict(counts)


def report(scores, docs, rows):
    positive, sides = accounting(rows, len(docs))
    for j, doc in enumerate(docs):
        if not sides.get(j) and 'topic' in doc:
            sides[j].add((doc['topic'], doc['side']))
    return dict(metrics=measure(scores, rows).mean(0).tolist(),
                top=composition(scores, rows, sides, positive),
                switches=switches_won(scores, rows))


def fit(out, pins):
    docs, rows, q, d = load(pins)
    scores, wl, ws = frozen(docs, rows, q, d)
    save(out / 'summary.json', dict(
        fit={name: report(s, docs, rows) for name, s in scores.items()},
        errors=gaps(scores['F'], rows, q, d),
        visits=dict(lex=stats(wl), sae=stats(ws), total=stats(ws + wl)),
        active={name: [float(x) for x in np.percentile(t['active'], [5, 50, 95])]
                for name, t in [('q', q), ('d', d)]}))


if __name__ == '__main__':
    fit(Path(sys.argv[1]), sys.argv[2:])
