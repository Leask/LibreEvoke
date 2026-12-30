"""Metadata-only evidence absent from the original title vocabulary."""

from collections import defaultdict
from contextlib import chdir
from html import unescape
import re

import numpy as np
import pyarrow.parquet as pq

from l1_encode import check
from l11_metrics import lexical
from l13_data import GAINS, group
from l14_data import US, raw
from l15_slates import receipt
from l110_fresh import fingerprint
from l111_data import crossed
from l113_expand import extension

FIELDS = ['product_brand', 'product_color', 'product_bullet_point', 'product_description']
LIMIT = 2000
SEED = 12901


def terms(s):
    return set(re.findall(r'\w+', s.casefold()))


def missing(title, fields):
    clean = [terms(unescape(re.sub(r'<[^>]*>', ' ', (v or '')[:LIMIT]))) for v in fields]
    known = terms(title)
    structured = (clean[0] | clean[1]) - known
    prose = (clean[2] | clean[3]) - known
    return structured, prose, structured | prose


def catalog(raw_edges, q_sparse, d_sparse):
    """Replay the metadata order of L1.13; never assign a product by title alone."""
    product_file = raw('products')
    t = pq.read_table(product_file, filters=US[:1], columns=['product_id', 'product_title'])
    products = {p: (s or '')[:500] for p, s in zip(*t.to_pydict().values(), strict=True)}
    tab = pq.read_table(raw('examples'), filters=US + [('split', '=', 'train')],
                        columns=['query_id', 'query', 'product_id', 'esci_label'])
    names, by = {}, defaultdict(dict)
    for qid, q, p, grade in zip(*tab.to_pydict().values(), strict=True):
        check(names.setdefault(qid, q) == q and p not in by[qid], 'Duplicate')
        by[qid][p] = GAINS[grade]
    e = [(i, j, a, b) for i, j, a, b in crossed(by, names) if group(products[a]) != group(products[b])]
    qi = sorted({q for i, j, _, _ in e for q in (i, j)})
    di = sorted({p for _, _, a, b in e for p in (a, b)})
    extra = sorted(set().union(*(by[qi[i]].keys() for i in np.unique(raw_edges[:, :2]))) - set(di))
    queries = [names[i] for i in qi]
    titles = [products[i] for i in di + extra]
    old, new = titles[:len(di)], titles[len(di):]
    with chdir('../cross-v111'):
        check(fingerprint(dict(query=queries, document=old)) == receipt('cross')['catalog'], 'Order')
    with chdir('../consensus-v113'):
        check(fingerprint(new) == receipt('inventory')['titles'], 'Additional titles')
    q, _ = lexical([dict(text=s) for s in queries], [dict(text=s) for s in old])
    check((q != q_sparse).nnz == 0, 'Lexical query')
    delta = extension(queries, old, new) - d_sparse
    check(not delta.nnz or abs(delta.data).max() < 5.e-7, 'Lexical document')
    vocab = {}
    for text in old + queries:
        for w in re.findall(r'\w+', text.casefold()):
            vocab.setdefault(w, len(vocab))
    return product_file, di + extra, titles, vocab


def permute(count, block):
    out = np.arange(len(count))
    bucket = np.floor(np.log2(1. + count))
    for k in np.unique(block):
        rng = np.random.default_rng(SEED + int(k))
        for b in np.unique(bucket[block == k]):
            ix = np.flatnonzero((block == k) & (bucket == b))
            ids = rng.permutation(ix)
            out[ids] = np.roll(ids, 1)
    return out


def gather(questions, blocks, raw_edges, q, d, alpha):
    path, ids, titles, vocab = catalog(raw_edges, q, d)
    docs, at, rev = np.unique(questions[:, 1], return_index=True, return_inverse=True)
    check(np.array_equal(blocks[at][rev], blocks), 'Shared documents')
    lookup = {ids[j]: i for i, j in enumerate(docs)}
    tab = pq.read_table(path, filters=US[:1] + [('product_id', 'in', list(lookup))],
                        columns=['product_id'] + FIELDS, use_threads=False)
    check(len(tab) == len(lookup), 'Incomplete evidence')
    fields = [None] * len(docs)
    for pid, *vals in zip(*tab.to_pydict().values(), strict=True):
        idx = lookup[pid]
        check(fields[idx] is None, 'Ambiguous product')
        fields[idx] = missing(titles[docs[idx]], vals)
    counts = np.array([[len(w) for w in v] for v in fields])
    encoded = [[{vocab[t] for t in a if t in vocab} for a in vals] for vals in fields]
    scoped = np.array([[len(w) for w in v] for v in encoded])
    shuffle = permute(counts[:, 2], blocks[at])
    data = np.zeros((len(questions), 4))
    for i, (qi, di) in enumerate(questions):
        index = rev[i]
        a, b = q.indptr[qi:qi + 2]
        token = dict(zip(q.indices[a:b], q.data[a:b].astype(float)))
        # Remove words already paid for by the recipient even on placebo.
        original = d.indices[d.indptr[di]:d.indptr[di + 1]]
        other = encoded[shuffle[index]][2].difference(original)
        for j, words in enumerate([*encoded[index], other]):
            data[i, j] = sum(token[t] for t in token.keys() & words)
    summary = dict(documents=len(docs), terms=counts.sum(0).tolist(),
                   vocabulary=scoped.sum(0).tolist(), title=int(d[docs].nnz),
                   fixed=int((shuffle == np.arange(len(docs))).sum()),
                   matched=(data > 0).sum(0).tolist(), idf=data.sum(0).tolist())
    return data * alpha, summary
