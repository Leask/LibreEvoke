"""Candidate-local evidence. Gold and offline teacher scores are targets only."""

import argparse
from contextlib import chdir
import json
from pathlib import Path
import time

import numpy as np
from scipy import sparse

from l1_encode import check, digest, write_json
from l11_metrics import lexical, load_vectors, top, work
from l12_witness import DATA, OLD, source


def zscore(a):
    return (a - a.mean(1, keepdims=True)) / np.maximum(a.std(1, keepdims=True), 1.e-6)


def load(name, role):
    path = DATA / name / (role + '.npz')
    meta = json.loads(Path(f'results/encode-{name}.json').read_text())
    check(digest(path) == meta[role]['digest'], 'Input mismatch')
    with np.load(path) as data:
        def csr(column):
            return sparse.csr_matrix((data[column], data['indices'], data['ptr']),
                                     shape=tuple(data['shape']))

        return csr('values'), csr('winners'), data['means'].astype('f')


def group_stats(row, group, weight, size):
    """Aggregate each document independently even if token ordinals coincide."""
    keys, inverse = np.unique(row * (1 << 32) + group, return_inverse=True)
    owner = keys >> 32
    total = np.bincount(inverse, weights=weight)
    best = np.zeros(len(keys))
    np.maximum.at(best, inverse, weight)
    count = np.bincount(owner, minlength=size)
    maximum = np.zeros(size)
    np.maximum.at(maximum, owner, total)
    mass = np.bincount(owner, weights=best, minlength=size)
    sum_sq = np.bincount(owner, weights=total ** 2, minlength=size)
    return [count, maximum, mass, sum_sq]


def evidence(q, docs, df, qw, dw):
    """Each candidate is a row, each matched atom a column of this Q64 slice."""
    size = len(docs)
    value = q * docs
    score = value.sum(1)
    norm = np.maximum(score, 1.e-8)
    hit = docs > 0
    peak = value.max(1)
    posting = [score, hit.sum(1), hit.mean(1), hit @ q, docs.sum(1),
               peak, peak / norm, (value ** 2).sum(1) / norm ** 2,
               value @ df, (hit @ df) / np.maximum(hit.sum(1), 1),
               np.linalg.norm(docs, axis=1), score / max(q.sum(), 1.e-8)]
    r, c = np.nonzero(hit)
    qt, dt = qw[c].astype(np.int64), dw[r, c].astype(np.int64)
    check(np.all(qt > 0) and np.all(dt > 0), 'Invalid witness')
    witness = []
    for group in (qt, dt, qt * 65536 + dt):
        count, maximum, mass, squared = group_stats(r, group, value[r, c], size)
        witness.extend([count, count / np.maximum(1, hit.sum(1)), maximum / norm,
                        mass, mass / norm, squared / norm ** 2])
    witness.append(witness[0] / len(np.unique(qw)))
    return np.stack(posting, 1), np.stack(witness, 1)


def judgments(queries, docs, selected):
    y = np.zeros((len(queries), len(docs)), dtype=np.int8)
    judged = np.zeros_like(y, dtype=bool)
    for i, q in enumerate(queries):
        if 'grades' in q:
            for j, gain in q['grades'].items():
                y[i, j] = gain
                judged[i, j] = True
        else:
            y[i, q['pos']] = 1
            judged[i, q['pos']] = True
    return dict(y=np.take_along_axis(y, selected, axis=1),
                judged=np.take_along_axis(judged, selected, axis=1),
                ideal=np.sort(y, axis=1)[:, :-11:-1],
                total=(y > 0).sum(1), exact=(y == 3).sum(1))


def build(split):
    if split not in ('fit', 'tune'):
        check(Path('results/lock.json').is_file(), 'Select on tune before evaluation')
    name = split if split in ('fresh', 'wands') else 'panel'
    db = source(name)
    qids = [i for i, q in enumerate(db['query']) if name != 'panel' or q['split'] == split]
    dids = np.array([i for i, d in enumerate(db['document'])
                     if split != 'fit' or d['split'] == 'fit'])
    queries = [db['query'][i] for i in qids]
    docs = [db['document'][i] for i in dids]
    check(len(queries) and len(docs) >= 100, split)
    qs, qw, qm = (a[qids] for a in load(name, 'query'))
    ds, dw, dm = (a[dids] for a in load(name, 'document'))
    started = time.perf_counter()
    indices, values = [], []
    for i in range(0, len(qids), 64):
        score = (qs[i:i + 64] @ ds.T).toarray()
        indices.append(top(score))
        values.append(np.take_along_axis(score, indices[-1], 1))
    selected = np.vstack(indices)
    raw = np.vstack(values)
    sparse_ms = (time.perf_counter() - started) * 1000 / len(qids)
    targets = judgments(queries, db['document'], dids[selected])
    if name != 'wands':
        with chdir(OLD):
            teacher = [load_vectors(DATA / f'{name}.json', '9B', role, len(db[role]))
                       for role in ('query', 'document')]
        targets['teacher'] = np.stack([teacher[1][dids[ix]] @ teacher[0][qid]
                                      for ix, qid in zip(selected, qids)])
    lq, ld = lexical(queries, docs)
    freq = np.log((len(docs) + 1) / (1 + np.bincount(ds.indices, minlength=ds.shape[1])))
    posting, witness, pooled, latency, touched = [], [], [], [], []
    lengths = np.diff(ds.indptr)
    dn = np.sqrt(ds.multiply(ds).sum(1).A1)
    for i, ix in enumerate(selected):
        start = time.perf_counter_ns()
        a, b = qs.indptr[i:i + 2]
        cols = qs.indices[a:b]
        la, lb = lq.indptr[i:i + 2]
        bm25 = ld[ix][:, lq.indices[la:lb]] @ lq.data[la:lb]
        p, w = evidence(qs.data[a:b], ds[ix][:, cols].toarray(), freq[cols],
                        qw.data[a:b], dw[ix][:, cols].toarray())
        posting.append(np.column_stack((p, bm25, lengths[ix], dn[ix])))
        witness.append(w)
        pooled.append(dm[ix] @ qm[i])
        latency.append((time.perf_counter_ns() - start) / 1.e6)
        touched.append(int(lengths[ix].sum()))
    p, w, m = [np.asarray(a, dtype='f') for a in (posting, witness, pooled)]
    check(np.allclose(raw, p[:, :, 0], rtol=1.e-5), 'Sparse score mismatch')
    base = zscore(raw)
    blend = base + .2 * zscore(p[:, :, -3])
    # Relative features prevent corpus-wide leakage through normalization.
    path = DATA / f'{split}.npz'
    np.savez(path, **targets, ids=dids[selected], domain=[q['domain'] for q in queries],
             raw=raw, base=base, blend=blend, p=zscore(p), w=zscore(w),
             m=zscore(m)[:, :, None])
    stats = dict(path=digest(path), n=len(queries), docs=len(docs),
                 retrieval_ms=sparse_ms, features_ms=np.percentile(latency, [50, 95]).tolist(),
                 witnesses_per_doc=float(lengths.mean()), max_bytes=int(2 * lengths.max()),
                 forward_atoms=float(np.mean(touched)), sparse_visits=float(work(qs, ds).mean()),
                 source=digest(Path(__file__)))
    write_json(Path(f'results/features-{split}.json'), stats)
    print(split, stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('splits', nargs='+', choices=['fit', 'tune', 'dev', 'fresh', 'wands'])
    for split in parser.parse_args().splits:
        build(split)
