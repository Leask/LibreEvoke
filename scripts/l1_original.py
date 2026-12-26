"""L1 original-input reconstruction and lexical parity, never a locked test."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from l1_encode import digest, write_json
from l1_rank import N, OLD, lexical, panels
from ng88_math import ranked, score
from ng80_lexical import Tokenizer
from ng85_data import ANCHORS, read, require, rows
from ng85_targets import lexical_corpus

LIBS = {
    'libtext.so': '976c408efd8588df5bd437bc317986716a8cb5b7bfbfb3eb5a2a9ad7c521c1c9',
    'libicudata.so.78': '3a08c11ef1d168a1edc3b0437cecb8b42e621f67706980a0502c97364bf744a7',
    'libicui18n.so.78': '14b42ecb935cb21758a24a61052e7b4cd410553e4deae37736cd8c748a1511f4',
    'libicuuc.so.78': '1eb54ce8839e953fbaa755522f3488039d879be3a61b272df3cabd6c00f08d2d',
}


def verify_text(row, full, key):
    require(hashlib.sha256(full.encode()).hexdigest() == row['original_text_sha256']
            and len(full) == row['source_characters']
            and len(row[key]) == row['visible_characters'] and full.startswith(row[key]),
            'text or prefix mismatch')
    return row[key] != full


def originals(base):
    queries, _, _ = panels(base)
    for name, sha in ANCHORS.items():
        if name.endswith('bank.npz'):
            continue
        require(digest(base / name) == sha, name)
    old = base / 'NG-0080/readout-v1/prepare'
    full = {v['query_id']: v['query'] for v in read(old / 'queries.json')}
    labels = read(old / 'labels.json')
    fiqa = base / 'NG-0084/fiqa-train-v1'
    for name in ('documents.jsonl', 'train.jsonl'):
        require(digest(fiqa / name) == read(fiqa / 'manifest.json')['outputs'][name],
                'FiQA changed')
    extra = {v['query_id']: v for v in rows(fiqa / 'train.jsonl')}
    texts = {str(v['_id']): (v['title'] + '\n' + v['text']).strip()
             for v in rows(fiqa / 'documents.jsonl')}
    source = {v['key']: v['text'] for v in rows(base / 'NG-0067/data/documents.jsonl')}
    docs = rows(base / 'documents.jsonl')
    ids = {}
    changed_d = {}
    changed_q = {}
    for i, row in enumerate(docs):
        key = row['source_id']
        if row['source'] == 'fiqa':
            ids[key] = i
            value = texts[key]
        else:
            value = source[key]
        if verify_text(row, value, 'text'):
            changed_d[i] = value
    require(len(ids) == 57600 and len(docs) == N, 'document pool')
    for i, row in enumerate(queries):
        key = row['query_id']
        if row['subset'] == 'fiqa':
            value = extra[key]['query']
            gold = [ids[str(o)] for o in extra[key]['positive_ids']]
        else:
            value = full[key]
            gold = labels[i]
        require(row['positives'] == gold, 'qrels mismatch')
        if verify_text(row, value, 'query'):
            changed_q[i] = value
    return docs, queries, changed_d, changed_q


def make_lexical(docs, queries, tokenize):
    matrix, vocab, rms = lexical_corpus(docs, tokenize)
    values, ids, ptr = [], [], [0]
    for q in queries:
        tf = Counter(tokenize(q['query']))
        columns = [vocab[t] for t in tf if t in vocab]
        weights = np.asarray([tf[t] for t in tf if t in vocab], dtype=np.float32)
        weights = .1 * weights / max(float(weights @ rms[columns]), 1e-12)
        ids.extend(columns)
        values.extend(weights.tolist())
        ptr.append(len(ids))
    return matrix, sparse.csr_matrix(
        (values, ids, ptr), shape=(len(queries), len(vocab)), dtype=np.float32)


def verify_lexical(reference, replay, rankings, questions):
    diagnostics = []
    for ref, new in zip(reference, replay, strict=True):
        a, b = ref.tocsr(copy=True), new.tocsr(copy=True)
        a.sort_indices()
        b.sort_indices()
        require(a.shape == b.shape and np.array_equal(a.indptr, b.indptr)
                and np.array_equal(a.indices, b.indices), 'lexical support drift')
        # Positive float32 weights: bit distance is the number of ULP steps.
        require(a.dtype == b.dtype == np.float32 and (a.data > 0).all()
                and (b.data > 0).all() and np.isfinite(b.data).all(), 'weights')
        steps = int(np.abs(a.data.view('i4') - b.data.view('i4')).max())
        require(steps <= 32, 'lexical float32 drift')
        diagnostics.append(dict(steps=steps, count=int(a.nnz),
                                error=float(np.max(np.abs(a.data - b.data)))))
    matrix, queries = replay
    matrix = matrix.tocsc()
    val = [i for i, q in enumerate(questions) if q['split'] == 'validation']
    with rankings.open() as f:
        for i, line in zip(val, f, strict=True):
            row = json.loads(line)
            require(row['query_id'] == questions[i]['query_id'], 'query id')
            actual = ranked(score(matrix, queries[i])[0], questions[i]['positives'])
            for key in ('top100', 'gold_ranks', 'ndcg10', 'recall100'):
                require(actual[key] == row['bm25'][key], 'lexical rank drift')
    return dict(weights=diagnostics, exact_ranks=len(val))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    base, out = args.input, args.out
    out.mkdir(parents=True, exist_ok=False)
    docs, queries, doc_delta, query_delta = originals(base)
    print('exact original matches; changed:', len(doc_delta), len(query_delta), flush=True)
    write_json(out / 'changed.json', dict(document=doc_delta, query=query_delta))
    folder = base / 'NG-0080/lexical-runtime-v2'
    for name, sha in LIBS.items():
        lib = folder if name == 'libtext.so' else folder / 'toolchain/usr/lib/x86_64-linux-gnu'
        require(digest(lib / name) == sha, name)
    tokenize = Tokenizer(folder / 'libtext.so')
    diagnostics = verify_lexical(
        lexical(base), make_lexical(docs, queries, tokenize),
        base / OLD / 'baseline-rank/rankings.jsonl', queries)
    print('lexical parity OK', flush=True)
    for i, text in doc_delta.items():
        docs[i]['text'] = text
    for i, text in query_delta.items():
        queries[i]['query'] = text
    matrix, q = make_lexical(docs, queries, tokenize)
    sparse.save_npz(out / 'bm25.npz', matrix)
    sparse.save_npz(out / 'lexical-queries.npz', q)
    outputs = {name: digest(out / name)
               for name in ('changed.json', 'bm25.npz', 'lexical-queries.npz')}
    write_json(out / 'complete.json', dict(
        changed_documents=len(doc_delta), changed_queries=len(query_delta),
        changed_validation=sum(queries[i]['split'] == 'validation' for i in query_delta),
        files=outputs, lexical_parity=True, parity=diagnostics, source=digest(Path(__file__))))


if __name__ == '__main__':
    main()
