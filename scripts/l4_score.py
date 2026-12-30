"""Full-collection L4 retrieval. Never use a judgment as a scoring feature."""

from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy import sparse

from l4_encode import ROOT, array_digest, check, save, supply, verify
from l4_wikiqa import normalized, stable


LEX = 0.004739119311605699


def encoded(src, role, texts):
    files = sorted(src.glob(role + '-*.npz'))
    check(len(files) == math.ceil(len(texts) / 256), 'Shard count')
    parts = []
    for i, path in enumerate(files):
        check(path.name == f'{role}-{i:04d}.npz', 'Shard order')
        with np.load(path, allow_pickle=False) as raw:
            parts.append({k: raw[k] for k in raw.files})
    table = {k: np.concatenate([block[k] for block in parts]) for k in parts[0]}
    witness = json.loads((src / 'witness.json').read_text())
    for i, text in enumerate(texts):
        key = role + ':' + sha256(text.encode()).hexdigest()
        check(witness[key][2] == array_digest(*(a[i] for a in table.values())), 'Bound row')
    keys, w = table['keys'], table['weights']
    check(keys.shape == w.shape == (len(texts), 64 if role == 'query' else 192)
          and (np.diff(keys, axis=1) > 0).all() and w.dtype == np.float16
          and np.isfinite(w).all() and w.min() >= 0 and w.max(axis=1).min() > 0,
          'Invalid support')
    return table


def semantic(rows):
    i, j = np.nonzero(rows['weights'])
    return sparse.csr_matrix((rows['weights'][i, j].astype(float), (i, rows['keys'][i, j])),
                             shape=(len(rows['keys']), 32768))


def lexical(queries, docs):
    rows = [Counter(normalized(t).split()) for t in docs]
    df = Counter(t for row in rows for t in row)
    ids = {t: i for i, t in enumerate(sorted(df))}
    avg = sum(row.total() for row in rows) / len(rows)
    check(avg > 0, 'No lexical units')
    di, dj, dw = [], [], []
    for i, row in enumerate(rows):
        reg = 1.2 * (.25 + .75 * row.total() / avg)
        for t, tf in row.items():
            di.append(i)
            dj.append(ids[t])
            idf = math.log1p((len(rows) - df[t] + .5) / (df[t] + .5))
            dw.append(idf * tf * 2.2 / (reg + tf))
    qi, qj = [], []
    for i, text in enumerate(queries):
        for t in sorted(set(normalized(text).split()) & ids.keys()):
            qi.append(i)
            qj.append(ids[t])
    q = sparse.csr_matrix((np.ones(len(qi)), (qi, qj)), shape=(len(queries), len(ids)))
    d = sparse.csr_matrix((dw, (di, dj)), shape=(len(rows), len(ids)))
    return q, d


def traverse(q, d):
    """Independent CSC posting walk and CSR matrix readout, including zeros."""
    check(q.has_canonical_format and d.has_canonical_format, 'Sparse duplicates')
    ref = (q @ d.T).toarray()
    scores = np.zeros_like(ref)
    work = np.zeros(len(ref), np.int64)
    inv = d.tocsc()
    for i in range(q.shape[0]):
        for j in range(q.indptr[i], q.indptr[i + 1]):
            k = q.indices[j]
            loc = slice(inv.indptr[k], inv.indptr[k + 1])
            scores[i, inv.indices[loc]] += q.data[j] * inv.data[loc]
            work[i] += loc.stop - loc.start
    check(np.allclose(scores, ref, rtol=2e-14, atol=0)
          and np.array_equal(q.sign() @ np.diff(inv.indptr), work), 'Score replay')
    return scores, work


def ranks(scores, items):
    check(scores.shape[0] == len(items) and np.isfinite(scores).all(), 'Scores')
    counts = []
    for row, item in zip(scores, items, strict=True):
        positives = [int(j) for j, m in item['marks'].items() if max(m['labels'])]
        check(positives, 'Ranking requires a known positive')
        # Canonical document order is already ascending SHA-256.
        pos = np.argsort(-row, kind='stable').argsort()[positives] + 1
        dcg = np.sum(1 / np.log2(pos[pos <= 10] + 1))
        idcg = np.sum(1 / np.log2(2 + np.arange(min(len(pos), 10))))
        counts.append([dcg / idcg, np.mean(pos <= 100), float(pos.min() == 1)])
    return np.asarray(counts)


def bucket(spans, mark):
    """Classify a document's winner spans using labels only after retrieval."""
    labels = mark['labels']
    start = 0
    result = np.full(len(spans), 2, np.int8)
    for length, y in zip(mark['lengths'], labels, strict=True):
        inside = (spans[:, 0] >= start) & (spans[:, 1] <= start + length)
        result[inside & (spans[:, 1] > spans[:, 0])] = y
        start += length + 1
    return result


def bindings(q, d, i, j, mark):
    """Per-query-key weights in three buckets: other, supported, unassigned."""
    _, qi, dj = np.intersect1d(q['keys'][i], d['keys'][j], assume_unique=True, return_indices=True)
    mat = np.zeros((3, len(q['keys'][i])))
    mat[bucket(d['spans'][j, dj], mark), qi] = d['weights'][j, dj]
    return mat


def coverage(q, d, scores, panel):
    details, n = [], Counter()
    for i, item in enumerate(panel):
        matched = False
        visible = False
        for key, mark in item['marks'].items():
            j = int(key)
            parts = bindings(q, d, i, j, mark) @ q['weights'][i].astype(float)
            check(np.isclose(parts.sum(), scores[i, j], rtol=2e-14, atol=0), 'Lost score')
            n['judged'] += 1
            if max(mark['labels']):
                details.append(parts)
                n['positive'] += 1
                n['zero_support'] += int(parts[1] == 0)
                visible |= set(mark['labels']) == {0, 1}
                matched |= min(parts[:2]) > 0
        n['human_contrast'] += int(visible)
        n['both_have_credit'] += int(matched)
    total = np.asarray(details).sum(axis=0)
    return dict(counts=dict(n), credit=total.tolist(),
                fractions=(total / total.sum()).tolist() if total.sum() > 0 else None)


def stats(work):
    return dict(mean=float(work.mean()), p95=float(np.quantile(work, .95, method='higher')))


def baseline(docs, panel, q, d):
    bm, bw = traverse(*lexical([r['query'] for r in panel], docs))
    sae, sw = traverse(semantic(q), semantic(d))
    mix = sae + LEX * bm
    scores = dict(bm25=bm, sae=sae, frozen=mix)
    results = {k: ranks(v, panel).mean(0).tolist() for k, v in scores.items()}
    work = dict(bm25=stats(bw), sae=stats(sw), frozen=stats(bw + sw))
    return scores, dict(metrics=results, work=work, coverage=coverage(q, d, sae, panel),
                        documents=len(docs), queries=len(panel), checksum=array_digest(bm, sae, mix))


def main(out, name, pin):
    source = supply()
    src = verify(ROOT / 'runs' / name, pin)
    check(json.loads((src / 'summary.json').read_text())['phase'] == 'corpus', 'Wrong phase')
    docs = json.loads((source / 'docs.json').read_text())
    panel = json.loads((source / 'train.json').read_text())[:32]
    q = encoded(src, 'query', [r['query'] for r in panel])
    d = encoded(src, 'document', docs)
    scores, result = baseline(docs, panel, q, d)
    for name, matrix in scores.items():
        np.save(out / (name + '.npy'), matrix, allow_pickle=False)
    save(out / 'metrics.json', result)
    print(stable(result))


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
