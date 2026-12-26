"""Select a reproducible, small L1.1 development corpus, never the locked test."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from l1_encode import bind, check
from l1_rank import DOMAINS, panels


def canonical(text):
    return ' '.join(text.casefold().split())


def clip(text):
    return ' '.join(text.split()[:144])[:900].strip()


def key(value):
    return hashlib.sha256(f'l11:{value}'.encode()).hexdigest()


def build(base, fit=384, tune=64, dev=128):
    queries, _, _ = panels(base)
    with (base / 'documents.jsonl').open() as f:
        raw = [clip(json.loads(line)['text']) for line in f]
    seen, doc_splits, lookup, question, document = set(), {}, {}, [], []

    def include(i, split):
        text = raw[i]
        value = canonical(text)
        if value not in lookup:
            lookup[value] = len(document)
            document.append(dict(id=i, text=text, split=split))
        return lookup[value]

    for name, source, target in [('dev', 'validation', dev), ('tune', 'fit', tune),
                                 ('fit', 'fit', fit)]:
        for domain in sorted(DOMAINS):
            count = 0
            rows = [r for r in queries if r['split'] == source and r['subset'] == domain]
            for row in sorted(rows, key=lambda r: key(r['query_id'])):
                q = clip(row['query'])
                pos = row['positives']
                if not q or canonical(q) in seen or not pos:
                    continue
                if any(not raw[i] or doc_splits.get(canonical(raw[i]), name) != name
                       for i in pos):
                    continue
                # Validation lacks candidate arrays. Sample all splits identically.
                draws = [int(key((row['query_id'], j)), 16) % len(raw) for j in range(8)]
                candidates = [i for i in draws if raw[i] and i not in pos
                              and doc_splits.get(canonical(raw[i]), name) == name]
                if len(candidates) < 2:
                    continue
                chosen = pos + candidates[:2]
                for i in chosen:
                    doc_splits[canonical(raw[i])] = name
                    include(i, name)
                seen.add(canonical(q))
                question.append(dict(id=row['query_id'], text=q, split=name,
                                     domain=domain, pos=sorted({include(i, name) for i in pos})))
                count += 1
                if count == target:
                    break
            check(count == target, f'{domain} {name} insufficient rows')
    return dict(query=question, document=document)


def fresh(path, previous):
    pairs = json.loads(path.read_text())
    known = {canonical(r['text']) for side in previous.values() for r in side}
    questions, docs = [], []
    for row in pairs:
        q, d = clip(row['query']), clip(row['answer'])
        if canonical(q) in known or canonical(d) in known:
            continue
        known.update([canonical(q), canonical(d)])
        questions.append(dict(id=row['id'], text=q, split='transfer',
                              domain='parliament', pos=[len(docs)]))
        docs.append(dict(id=row['id'], text=d, split='transfer'))
    check(len(docs) >= 256, 'fresh panel too small')
    return dict(query=questions, document=docs)


def audit(panel):
    queries, docs = panel['query'], panel['document']
    for side in (queries, docs):
        check(len({canonical(r['text']) for r in side}) == len(side), 'duplicate rows')
        check(len({r['id'] for r in side}) == len(side), 'duplicate identities')
        check(all(not re.search(r'<(?:embedding|\|.*?\|)>', r['text']) for r in side),
              'special token')
    for q in queries:
        check(q['pos'] and all(0 <= i < len(docs) and docs[i]['split'] == q['split']
                               for i in q['pos']), 'cross-split positive')
    for side in (queries, docs):
        print(Counter(r['split'] for r in side), sum(len(r['text']) for r in side))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--fresh', action='store_true')
    args = parser.parse_args()
    dest = Path('data/panel.json')
    if args.fresh:
        selected = fresh(Path('data/parliament/pairs.json'), json.loads(dest.read_text()))
        dest = Path('data/fresh.json')
    else:
        selected = build(Path('../input'))
    audit(selected)
    bind(dest, selected)
