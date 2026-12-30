"""TRAIN-only L4.0b panel: full retrieval first, then family-safe diagnostics."""

from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

from l4_encode import (Encoder, ROOT, array_digest, check, record, save, sha,
                       supply, verify)
from l4_score import LEX, baseline, bindings, encoded, lexical, semantic, traverse
from l4_wikiqa import digest, stable


ENCODER = 'ac4c0fb3ed2a23f3800a10a6147c6efd6d8f0d29524a7b65565d6fde01200dff'
SCORER = 'ae94e3b5b6279aef652efd5e9128c9bba5c4911f6558aa6bc6600f873b53bcd9'


def fit():
    src = supply()

    def read(key):
        return json.loads((src / (key + '.json')).read_text())

    docs, mask = read('docs'), np.asarray(read('train_mask'), bool)
    panel = read('train') + read('null')
    check(len(panel) == len({x['group'] for x in panel}) == 160 and mask.sum() == 7957
          and all(mask[int(k)] for x in panel for k in x['marks']), 'TRAIN only')
    return docs, mask, panel


def shortlist(scores, mask, item):
    pool = np.flatnonzero(mask)
    orders = [pool[np.argsort(-s[pool], kind='stable')] for s in scores]
    f, b, a = orders
    docs = set(map(int, item['marks']))
    docs.update(f[:2])
    docs.update(f[8:11])
    docs.update(f[98:101])
    for left, right in ((a, b), (b, a)):
        rank = {k: i for i, k in enumerate(right)}
        docs.add(max(left[:10], key=rank.get))
    for band in (f[10:98], f[101:500], f[500:]):
        docs.add(min(band, key=lambda i: digest(f'41001:{item["id"]}:{i}')))
    check(mask[list(docs)].all(), 'Family leak')
    return sorted(map(int, docs))


def pairs(item):
    yes, no = [], []
    for key, mark in item['marks'].items():
        (yes if max(mark['labels']) else no).append(int(key))
    return [(j, k) for j in yes for k in no]


def win(a, b, j, k):
    return a > b or (a == b and j < k)


def strata(rows):
    """Permute only labels of documents with the same nuisance strata."""
    if not rows:
        return [], None
    med = np.median([s for _, _, _, _, values in rows for s in values])
    groups = defaultdict(list)
    for i, j, y, sizes, values in rows:
        key = tuple([int(n >= 128) for n in sizes] + [int(x >= med) for x in values])
        groups[key].append((i, j, y))
    picked = []
    rng = np.random.default_rng(41001)
    for key, group in sorted(groups.items()):
        if len({row[2] for row in group}) < 2:
            continue
        labels = rng.permutation([x[2] for x in group])
        for (i, j, y), permuted in zip(group, labels, strict=True):
            picked.append(dict(i=i, j=j, y=y, control=int(permuted), stratum=key))
    return picked, float(med)


def diagnose(q, d, scores, panel):
    rows = []
    n_wrong = possible = n_pairs = 0
    touched = set()
    for i, item in enumerate(panel):
        by_doc = {}
        for key, mark in item['marks'].items():
            j = int(key)
            mat = bindings(q, d, i, j, mark)
            by_doc[j] = mat.sum(0)
            parts = mat @ q['weights'][i].astype(float)
            check(np.isclose(parts.sum(), scores['sae'][i, j], atol=0, rtol=2e-14), 'Buckets')
            if set(mark['labels']) == {0, 1} and min(parts[:2]) > 0:
                y = mark['labels'].index(1)
                rows.append((i, j, y, mark['lengths'], [parts[1 - y], parts[y]]))
        for j, k in pairs(item):
            n_pairs += 1
            f = scores['frozen'][i]
            if win(f[j], f[k], j, k):
                continue
            touched.add(i)
            n_wrong += 1
            w = q['weights'][i].astype(float)
            adv = (by_doc[j] - by_doc[k])[w > 0]
            bm = scores['bm25'][i]
            possible += int(w.sum() * adv.max() + LEX * (bm[j] - bm[k]) > 0)
    usable, median = strata(rows)
    moved = {x['i'] for x in usable if x['y'] != x['control']}
    return usable, dict(total_pairs=n_pairs, wrong_pairs=n_wrong, wrong_queries=len(touched),
                        individually_reachable=possible, eligible=len(rows), median=median,
                        paired_docs=len(usable), paired_queries=len({x['i'] for x in usable}),
                        changed_queries=len(moved))


def main(out, corpus, cp, smoke, sp):
    import torch

    parent = verify(ROOT / 'runs' / corpus, cp)
    base = verify(ROOT / 'runs' / smoke, sp)
    check(sha(Path(__file__).with_name('l4_encode.py')) == ENCODER
          and sha(Path(__file__).with_name('l4_score.py')) == SCORER, 'Code drift')
    docs, mask, panel = fit()
    queries = [x['query'] for x in panel]
    d = encoded(parent, 'document', docs)
    old = encoded(parent, 'query', queries[:32])
    with torch.inference_mode():
        enc = Encoder()
        rows, witnesses = [], {}
        for t in queries:
            row, identity, witness = enc.row('query', t)
            rows.append(row)
            witnesses['query:' + digest(t)] = [identity, witness, array_digest(*row.values())]
        record(out, 'query-0000', rows)
        save(out / 'witness.json', witnesses)
    q = encoded(out, 'query', queries)
    check(all(np.array_equal(old[k], v[:32]) for k, v in q.items()), '32-row drift')
    bm, _ = traverse(*lexical(queries, docs))
    sae, _ = traverse(semantic(q), semantic(d))
    mix = sae + LEX * bm
    scores = dict(frozen=mix, sae=sae, bm25=bm)
    for key, a in scores.items():
        check(np.array_equal(np.load(base / (key + '.npy'), allow_pickle=False), a[:32]),
              '32-row frozen score drift')
    _, metrics = baseline(docs, panel[:144], {k: x[:144] for k, x in q.items()}, d)
    picked, audit = diagnose(q, d, scores, panel)
    slates = [shortlist((mix[i], bm[i], sae[i]), mask, r) for i, r in enumerate(panel)]
    save(out / 'locations.json', picked)
    save(out / 'slates.json', slates)
    np.savez(out / 'scores.npz', **scores)
    result = dict(train=metrics, diagnostic=audit, teacher_pairs=sum(map(len, slates)))
    save(out / 'summary.json', result)
    print(stable(result))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
