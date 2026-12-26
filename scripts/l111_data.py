"""Crossed human preferences, with component isolation and a separate search panel."""

from collections import Counter, defaultdict
from contextlib import chdir
from itertools import combinations
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse
from scipy.sparse.csgraph import connected_components
import torch

import l19_context
from l1_encode import bind, check, digest
from l11_metrics import lexical
from l12_witness import idle, load_model
from l13_data import GAINS, group
from l14_data import US, inputs, raw
from l15_slates import DATA, OLD, OUT, receipt
from l19_context import SPEC, CHUNK, encode
from l110_fresh import fingerprint, sample

PARENT = Path('../boundary-v110')
PREVIOUS = '36a6550ccb2dc639590922e98a49fc4565ae5c0d66d8e92b24a3e7310b3a0445'
TEST = 1024


def crossed(by, names):
    """Order each tuple so that q0 prefers a, and q1 prefers b."""
    unique = {}
    for i in sorted(by):
        unique.setdefault(group(names[i]), i)
    lookup = defaultdict(list)
    for i in unique.values():
        for p in by[i]:
            lookup[p].append(i)
    pairs = Counter(pair for ids in lookup.values() for pair in combinations(ids, 2))
    for (i, j), count in sorted(pairs.items()):
        if count < 2:
            continue
        for a, b in combinations(sorted(by[i].keys() & by[j].keys()), 2):
            gap = by[i][a] - by[i][b]
            if gap * (by[j][a] - by[j][b]) < 0:
                yield (i, j, a, b) if gap > 0 else (i, j, b, a)


def partition(edges, q, d):
    """Group identical normalized titles even if their product IDs differ."""
    title = np.unique([group(t) for t in d], return_inverse=True)[1].ravel()
    nodes = edges.copy()
    nodes[:, 2:] = len(q) + title[nodes[:, 2:]]
    row, col = np.repeat(nodes[:, 0], 3), nodes[:, 1:].ravel()
    size = len(q) + len(d)
    graph = sparse.csr_matrix((np.ones(len(row)), (row, col)), shape=(size, size))
    _, labels = connected_components(graph, directed=False)
    ids = labels[edges[:, 0]]
    check((labels[nodes] == ids[:, None]).all(), 'Split overlap')
    parts = np.random.default_rng(11101).permutation(np.unique(ids))
    bins = np.array_split(parts, [int(.60 * len(parts)), int(.80 * len(parts))])
    return {k: (edges[np.isin(ids, g)], ids[np.isin(ids, g)])
            for k, g in zip(('fit', 'cal', 'hold'), bins, strict=True)}


def build():
    with chdir(PARENT):
        check(digest(OUT / 'lock.json') == PREVIOUS, 'Parent lock')
        last = sample()
        check(fingerprint(last) == receipt('fresh')['catalog'], 'Last panel')
    with chdir(OLD):
        old = inputs()
        tbl = pq.read_table(raw('products'), filters=US[:1], columns=['product_id', 'product_title'])
        products = {p: (t or '')[:500] for p, t in zip(*(c.to_pylist() for c in tbl.columns), strict=True)}
        check(len(products) == len(tbl), 'Duplicate product')
        cols = ['query_id', 'query', 'product_id']
        tab = pq.read_table(raw('examples'), filters=US + [('split', '=', 'train')],
                            columns=cols + ['esci_label'])
        test = pq.read_table(raw('examples'), filters=US + [('split', '=', 'test')], columns=cols)
    names, by = {}, defaultdict(dict)
    for i, q, p, y in zip(*(c.to_pylist() for c in tab.columns), strict=True):
        check(names.setdefault(i, q) == q and p not in by[i], 'Duplicate training entry')
        by[i][p] = GAINS[y]
    rectangles = [(i, j, a, b) for i, j, a, b in crossed(by, names)
                  if group(products[a]) != group(products[b])]
    qids = sorted({k for i, j, _, _ in rectangles for k in (i, j)})
    pids = sorted({k for _, _, a, b in rectangles for k in (a, b)})
    qi, pi = [{k: i for i, k in enumerate(items)} for items in (qids, pids)]
    edges = np.array([(qi[i], qi[j], pi[a], pi[b]) for i, j, a, b in rectangles], dtype='int32')
    pool = dict(query=[names[i] for i in qids], document=[products[p] for p in pids])
    parts = partition(edges, pool['query'], pool['document'])

    exclude = {group(q) for q in [*names.values(), *old['q'], *last['query']]}
    excluded_titles = {group(t) for t in pool['document']}
    members, questions = defaultdict(set), {}
    for i, q, p in zip(*(c.to_pylist() for c in test.columns), strict=True):
        members[i].add(p)
        check(questions.setdefault(i, q) == q, 'Repeated query')
    fresh = {}
    for i in sorted(questions):
        key = group(questions[i])
        if key not in exclude and not any(group(products[p]) in excluded_titles for p in members[i]):
            fresh.setdefault(key, i)
    selected = np.random.default_rng(11102).permutation([fresh[k] for k in sorted(fresh)])[:TEST].tolist()
    check(len(selected) == TEST, 'Insufficient unseen groups')
    docs = sorted(set().union(*(members[i] for i in selected)))
    panel = dict(qid=selected, pids=docs, query=[questions[i] for i in selected],
                 document=[products[p] for p in docs])
    return pool, parts, panel


def prepare():
    idle()
    torch.set_num_threads(1)
    pool, parts, panel = build()
    files = {}
    for k, (edges, components) in parts.items():
        path = DATA / (k + '.npz')
        check(not path.exists(), 'Already prepared')
        np.savez(path, edges=edges, components=components)
        files[k] = dict(sha=digest(path), groups=len(np.unique(components)), n=len(edges),
                        queries=len(np.unique(edges[:, :2])), docs=len(np.unique(edges[:, 2:])))
        print(k, files[k])
    q, d = lexical(*[[dict(text=t) for t in pool[k]] for k in ('query', 'document')])
    for key, matrix in [('lq', q), ('ld', d)]:
        path = DATA / (key + '.npz')
        sparse.save_npz(path, matrix)
        files[key] = dict(sha=digest(path))
    bind(OUT / 'parts.json', files)
    idle()
    model, tok = load_model()
    projection = torch.from_numpy(np.random.default_rng(1901).standard_normal((768, 48)).astype('f')).cuda()
    for key, db in [('cross', pool), ('external', panel)]:
        records = {}
        for role in ('query', 'document'):
            for i in range(0, len(db[role]), CHUNK):
                path = DATA / f'{key}-{role}-{i:06}.npz'
                check(not path.exists(), 'Overwrite')
                np.savez(path, **encode(db[role][i:i + CHUNK], role, model, tok, projection))
                records[path.name] = dict(sha=digest(path), code=digest(Path(l19_context.__file__)))
        bind(OUT / (key + '.json'), dict(files=records, driver=digest(Path(__file__)),
                                         model=SPEC['sha256'], catalog=fingerprint(db),
                                         queries=len(db['query']), documents=len(db['document'])))
        print(key, len(db['query']), len(db['document']))


if __name__ == '__main__':
    prepare()
