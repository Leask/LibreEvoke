"""L2.39 FiQA source: reconstruct NG85 fit and document-only L1.0 shards."""

from collections import Counter
from hashlib import sha256
import json
import re

import numpy as np
from scipy import sparse

from l1_encode import check, digest, INPUTS, MODELS
from l11_metrics import cut
from l13_data import group

SEED = 23901
MANIFEST = '6d1da51fbc148930b97907abdb79c3f8324b5a07e1eb679cec15e3c7a73dc499'
CACHE = {
    'enc-v1': ('0a2d2f5e4f2bb2750b3c4744236757120bf90fe652cf9cddf964bf7856bda1d7',
               '5a423ca9526c052d97168b57bb1538b0ef1530a424aa0f24fb29e865eb9874b2'),
    'delta-v1': ('e5382a35d21340e64eee1a0be975fd01afd0381bfce7c5063a947cde80631a0a',
                 'e18a5d30c315f750a73c675669c1a484e6f6ee495d5953fc397e87b552d5dfd6'),
}


def sha(s):
    return sha256(s.encode()).hexdigest()


def split(queries, positives, docs):
    """Join through query identity, article ID or identical normalized evidence."""
    check(len(queries) == len(positives), 'Rows')
    roots = list(range(len(queries)))
    owner = {}

    def root(i):
        while roots[i] != i:
            roots[i] = roots[roots[i]]
            i = roots[i]
        return i

    for i, (q, pos) in enumerate(zip(queries, positives, strict=True)):
        check(q.strip() and pos and len(set(pos)) == len(pos), 'Empty or duplicated')
        keys = [('q', group(q))]
        for j in pos:
            keys.extend([('p', j), ('t', group(docs[j]))])
        for k in keys:
            a, b = root(i), root(owner.setdefault(k, i))
            roots[max(a, b)] = min(a, b)
    components = np.array([root(i) for i in range(len(roots))])
    readout = np.array([int(sha(f'{SEED}/{i}'), 16) % 4 == 0 for i in components])
    return components, readout


def source(old):
    folder = old / 'input/NG-0084/fiqa-train-v1'
    check(digest(folder / 'manifest.json') == MANIFEST, 'FiQA pin')
    pins = json.loads((folder / 'manifest.json').read_text())
    check(not pins['test_qrels_loaded'], 'Unexpected test data')

    def read(name):
        p = folder / (name + '.jsonl')
        check(digest(p) == pins['outputs'][p.name], 'Payload')
        with p.open() as f:
            return [json.loads(line) for line in f]

    articles = read('documents')
    full = {str(x['_id']): (x['title'] + '\n' + x['text']).strip() for x in articles}
    check(len(articles) == len(full) == 57638, 'Article IDs')
    ids = {p: j for j, p in enumerate(k for k, text in full.items() if text)}
    docs = [full[p] for p in ids]
    check(len(ids) == 57600, 'Empty quarantine')
    rows = read('train')
    check(len(rows) == 5500, 'FiQA queries')
    usable = []
    for i, row in enumerate(rows):
        pos = row['positive_ids']
        check(pos and all(str(p) in full for p in pos), 'Positive integrity')
        if all(str(p) in ids for p in pos):
            usable.append(i)
    check(len(usable) == 5466, 'FiQA eligibility')
    fit = [rows[i] for i in sorted(usable, key=lambda i: sha(f'NG85/fiqa-v1/{i}'))[:4096]]
    check(len({x['query_id'] for x in fit}) == 4096, 'Fit identity')
    qs = [row['query'] for row in fit]
    pos = [[ids[str(p)] for p in row['positive_ids']] for row in fit]
    comp, held = split(qs, pos, docs)
    check(768 <= held.sum() <= 2048 and len(set(comp[held])) >= 512, 'Small partition')
    path = old / 'input/documents.jsonl'
    check(digest(path) == INPUTS[path.name], 'Prefix manifest')
    patched, new, at = [], [], 0
    with path.open() as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            changed = row['source_characters'] != row['visible_characters']
            if i >= 233009:
                j = i - 233009
                check(row['source'] == 'fiqa' and ids[str(row['source_id'])] == j, 'Order')
                check(sha(docs[j]) == row['original_text_sha256']
                      and docs[j].startswith(row['text'])
                      and changed == (docs[j] != row['text']), 'Prefix integrity')
                if changed:
                    patched.append(j)
                    new.append(at)
            at += int(changed)
    check(i == 290608 and at == 25698 and len(new) == 11013, 'Patch count')
    return qs, pos, docs, comp, held, np.array(patched), np.array(new)


def shards(old, name, start, total):
    folder = old / 'run' / name / 'slideon'
    pin, receipt = CACHE[name]
    check(digest(folder / 'identity.json') == pin and digest(folder / 'complete.json') == receipt,
          'Document provenance')
    identity = json.loads((folder / 'identity.json').read_text())
    check(identity['model'] == MODELS['slideon'], 'Model drift')
    if name == 'enc-v1':
        check(identity['inputs'] == INPUTS and not identity['locked_test'], 'Source drift')
    parts = json.loads((folder / 'complete.json').read_text())['document']
    blocks, offset = [], 0
    for part in parts:
        check(part['file'] == f'document-{offset:06d}.npz', 'Shard name')
        if offset + part['rows'] > start:
            f = folder / part['file']
            check(digest(f) == part['sha256'], 'Shard hash')
            x = sparse.load_npz(f)
            check(x.shape == (part['rows'], 32768) and x.nnz == part['nnz'], 'Shape')
            blocks.append(x[max(0, start - offset):])
        offset += part['rows']
    check(offset == total, 'Missing shard')
    return sparse.vstack(blocks, format='csr')


def compact(x, k):
    x = x.astype(np.float32)
    x.data = x.data.astype(np.float16).astype(np.float32)
    check(np.isfinite(x.data).all(), 'Rounding')
    y = cut(x, k)
    check(y.has_canonical_format and np.diff(y.indptr).min() > 0, 'Empty row')
    return y


def documents(old, patched, new):
    original = shards(old, 'enc-v1', 233009, 290609)
    delta = shards(old, 'delta-v1', int(new.min()), 25698)
    indices = np.arange(original.shape[0])
    indices[patched] = original.shape[0] + new - new.min()
    check(np.array_equal(new, np.arange(new.min(), 25698)), 'Noncontiguous FiQA delta')
    return compact(sparse.vstack([original, delta], format='csr')[indices], 384)


def terms(s):
    return Counter(re.findall(r'\w+', s.casefold()))


def bm25(qs, docs):
    counts = [terms(s) for s in docs]
    df = Counter(t for row in counts for t in row)
    avg = sum(sum(row.values()) for row in counts) / len(counts)
    vocab = {t: i for i, t in enumerate(sorted(df))}

    def make(rows, query):
        data, indices, ptr = [], [], [0]
        for row in rows:
            norm = 1.2 * (.25 + .75 * sum(row.values()) / avg)
            for t in sorted(row.keys() & vocab.keys()):
                x = np.log((1 + len(docs)) / (.5 + df[t])) if query else 2.2 * row[t] / (norm + row[t])
                data.append(x)
                indices.append(vocab[t])
            ptr.append(len(data))
        arr = np.asarray(data, dtype=np.float32 if query else np.float16).astype(np.float32)
        return sparse.csr_matrix((arr, indices, ptr), shape=(len(ptr) - 1, len(df)))

    return make(map(terms, qs), True), make(counts, False)
