"""Private, two-reader blinded WANDS packets; no model-generated labels."""

from collections import Counter
from contextlib import chdir
import csv
import json
import os
from pathlib import Path
import secrets

import numpy as np

from l1_encode import bind, check, digest
from l12_witness import source
from l13_scores import D
from l15_slates import DATA, LEGACY, OUT, receipt

REVIEW = Path('review')


def assignments(mask, delta):
    """Match known controls once per query, without looking at their grade."""
    available = set(np.flatnonzero(mask).tolist())
    targets = np.flatnonzero(~mask & (np.abs(delta) > 1.e-12))
    for j in sorted(targets.tolist(), key=lambda i: (-abs(delta[i]), i)):
        def cost(k):
            return (np.sign(delta[j]) != np.sign(delta[k]),
                    abs(abs(delta[j]) - abs(delta[k])), abs(j - k), k)
        match = min(available, key=cost, default=None)
        if match is not None:
            available.remove(match)
        yield j, match


def order_delta(ranks):
    return np.mean([D[np.argsort(r, axis=1)] for r in ranks], axis=0) - D


def examples(db, raw, z):
    rows = []
    delta = order_delta(z['XA'])
    valid = np.flatnonzero(z['ideal'] > 0)
    check(len(valid) == 479 and np.sum(~z['judged'][valid]) == 1385, 'Coverage')
    for i in valid:
        q = db['query'][i]
        for j, control in assignments(z['judged'][i], delta[i]):
            for k in (j, control):
                if k is None:
                    continue
                idx = z['ids'][i, k]
                d = db['document'][idx]
                y = q['grades'].get(idx)
                check((k == j) == (y is None), 'Control mask')
                check((y or 0) == z['gains'][i, k], 'Control label')
                conflict = bool(y is None and (q['id'], d['id']) in raw)
                rows.append(dict(qid=q['id'], pid=d['id'], grade=y, conflict=conflict,
                                 target=k == j, matched_to=db['document'][z['ids'][i, j]]['id'],
                                 rank=k + 1, delta=float(delta[i, k]),
                                 query=q['text'], product=d['text']))
    return rows


def packet(rows, reader):
    blind = []
    for row in rows:
        key = secrets.token_hex(12)
        row[reader] = key
        blind.append(dict(id=key, query=row['query'], product=row['product'], judgment=None))
    secrets.SystemRandom().shuffle(blind)
    return blind


def main():
    os.umask(0o077)
    path = DATA / 'ranks-wands.npz'
    check(digest(path) == receipt('audit')['panels']['wands']['sha'], 'Frozen ranking')
    with chdir(LEGACY):
        db = source('wands')
        with (DATA / 'label.csv').open(encoding='utf-8', newline='') as f:
            raw = {(r['query_id'], r['product_id']) for r in csv.DictReader(f, delimiter='\t')}
    with np.load(path, allow_pickle=False) as z:
        rows = examples(db, raw, dict(z))
    targets = [r for r in rows if r['target']]
    controls = [r for r in rows if not r['target']]
    check(len({(r['qid'], r['pid']) for r in rows}) == len(rows), 'Duplicate ID')
    check(len(targets) == 668 and len({r['qid'] for r in targets}) == 161, 'Target count')
    readers = ('reader-a', 'reader-b')
    packets = {reader: packet(rows, reader) for reader in readers}
    check(len({r[k] for r in rows for k in readers}) == 2 * len(rows), 'Opaque ID collision')
    packets['private-key'] = [{k: v for k, v in r.items() if k not in ('query', 'product')}
                              for r in rows]
    hashes = {}
    for name, items in packets.items():
        dest = REVIEW / (name + '.jsonl')
        with dest.open('x', encoding='utf-8') as stream:
            for item in items:
                stream.write(json.dumps(item, ensure_ascii=False) + '\n')
        hashes[name] = digest(dest)
    result = dict(targets=len(targets), controls=len(controls), unmatched=len(targets) - len(controls),
                  conflicts=sum(r['conflict'] for r in targets),
                  duplicate_text=len(rows) - len({(r['query'], r['product']) for r in rows}),
                  grades=dict(Counter(str(r['grade']) for r in controls)))
    bind(OUT / 'packets.json', dict(code=digest(Path(__file__)), hashes=hashes,
                                   summary=result, source=digest(path)))
    print(result)


if __name__ == '__main__':
    main()
