"""Cross-fitted field-word selection at a per-document posting limit."""

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse

from l1_encode import check
from l129_fields import FIELDS, catalog, missing

SEED = 13001
BITS = 16
METHODS = ('learned', 'cell', 'heuristic', 'random', 'shuffled')


def evidence(pairs, edge, src, lexical):
    path, ids, _, vocab = catalog(edge, src[2][0], lexical)
    docs = np.unique(pairs[:, 1])
    lookup = {ids[i]: i for i in docs}
    table = pq.read_table(path, filters=[('product_locale', '=', 'us'),
                                         ('product_id', 'in', list(lookup))],
                          columns=['product_id'] + FIELDS, use_threads=False)
    rows, cols, data, seen = [], [], [], set()
    for pid, *fields in zip(*table.to_pydict().values(), strict=True):
        doc = lookup[pid]
        check(doc not in seen, 'Duplicate item')
        seen.add(doc)
        words = {}
        for i, text in enumerate(fields):
            for word in missing('', [text, '', '', ''])[0]:
                if word in vocab:
                    col = vocab[word]
                    words[col] = words.get(col, 0) | (1 << i)
        rows.extend([doc] * len(words))
        cols.extend(words.keys())
        data.extend(words.values())
    check(len(seen) == len(docs), 'Missing item')
    m = sparse.csr_matrix((np.asarray(data, dtype='i1'), (rows, cols)), shape=lexical.shape)
    overlap = m.multiply(lexical.sign()).nnz
    check(m.nnz - overlap == 3955184 and lexical[docs].nnz == 737367, 'Term count drift')
    return m


def records(m, title):
    r = m.tocoo(copy=False)
    label = np.asarray(title[r.row, r.col]).ravel() > 0.
    return r.col * BITS + r.data, label


def learn(metadata, title, train):
    m = metadata[train]
    t = title[train]
    width = m.shape[1]
    word, label = records(m, t)
    df = np.bincount(m.indices, minlength=width)
    title_df = np.bincount(t.indices, minlength=width)
    bin_id = np.floor(np.log2(1. + df)).astype(int)
    cell = np.repeat(bin_id * BITS, BITS) + np.tile(np.arange(BITS), width)
    n = np.bincount(word, minlength=len(cell))
    y = np.bincount(word, weights=label, minlength=len(cell))
    global_rate = label.mean()
    totals = np.bincount(cell, weights=n)
    successes = np.bincount(cell, weights=y)
    prior = (successes + 20. * global_rate) / (totals + 20.)
    pred = (y + 8. * prior[cell]) / (n + 8.)
    return title_df, df, cell, prior, pred


def priority(meta, title, model, rng):
    _, df, cells, prior, pred = model
    code, known = records(meta, title)
    cand = ~known
    row = np.repeat(np.arange(meta.shape[0]), np.diff(meta.indptr))[cand]
    ids = meta.indices[cand]
    code = code[cand]
    counts = np.bincount(row, minlength=meta.shape[0])
    budget = np.minimum(np.minimum(np.diff(title.indptr) // 8, counts), 2)
    # Shuffle word scores, not documents or frequencies, within each prior cell.
    active = np.flatnonzero(pred != prior[cells])
    bucket = cells[active]
    order = np.lexsort((rng.random(len(active)), bucket))
    ends = np.flatnonzero(np.diff(bucket[order])) + 1
    null = pred.copy()
    for ix in np.split(order, ends):
        null[active[ix]] = np.roll(null[active[ix]], 1)
    bits = code % BITS
    size = np.array([i.bit_count() for i in range(BITS)])
    rank = 5. * ((bits & 3) > 0) + size[bits] + .5 / (df[ids] + 1.)
    weights = dict(learned=pred[code], cell=prior[cells[code]], heuristic=rank,
                   random=rng.random(len(code)), shuffled=null[code])
    return row, ids, budget, weights


def keep(row, cols, weight, budget):
    # Stable word IDs break ties identically for all nonrandom methods.
    order = np.lexsort((cols, -weight, row))
    count = np.bincount(row, minlength=len(budget))
    start = np.repeat(np.cumsum(count) - count, count)
    return order[(np.arange(len(row)) - start) < budget[row[order]]]


def rewrite(meta, title, model, seed):
    rows, cols, budget, weights = priority(meta, title, model, np.random.default_rng(seed))
    origin = title.tocoo(copy=True)
    drop = keep(origin.row, origin.col, model[0][origin.col], budget)
    origin.data[drop] = 0.
    base = origin.tocsr()
    base.eliminate_zeros()
    check(np.array_equal(np.diff(base.indptr) + budget, np.diff(title.indptr)), 'Drop drift')
    yield 'deleted', base
    for name, w in weights.items():
        chosen = keep(rows, cols, w, budget)
        add = sparse.csr_matrix((np.ones(len(chosen), 'f'), (rows[chosen], cols[chosen])),
                                shape=title.shape)
        check(add.multiply(title).nnz == 0, 'Not a new term')
        out = base + add
        check(np.array_equal(out.indptr, title.indptr), 'Posting inflation')
        yield name, out
