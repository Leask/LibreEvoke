"""Recover the L1.11 train catalog exactly; expose only FIT supervision."""

from collections import defaultdict
from contextlib import chdir
from itertools import combinations
from pathlib import Path
import re
import unicodedata

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from l1_encode import bind, check, digest
from l13_data import GAINS, group
from l15_slates import DATA, OUT, receipt
from l110_fresh import fingerprint
from l111_data import OLD as SOURCE, US, crossed, raw
from l111_pairs import read
from l112_data import OLD as CROSS
from l112_train import identity

PARENT = '8fd0938d73fb59c5f22d00037855c872a0bd69392858a1cc491d6dcb165fed71'
PRIOR = Path('../atom-v112')


def verify():
    with chdir(PRIOR):
        check(digest(OUT / 'lock.json') == PARENT, 'Parent lock')
        check(receipt('lock')['config'] == identity(), 'Parent drift')


def words(value):
    return set(re.findall(r'[^\W_]+', unicodedata.normalize('NFKC', value or '').casefold()))


def families(titles, colors):
    """Exact normalized title or near-duplicate core; transitive closure."""
    vocab, first = {}, {}
    left, right, rows, cols = [], [], [], []
    for i, (t, c) in enumerate(zip(titles, colors, strict=True)):
        left.append(first.setdefault(group(t), i))
        right.append(i)
        core = {x for x in words(t) - words(c) if not x.isdigit()}
        if len(core) >= 5:
            for x in sorted(core):
                rows.append(i)
                cols.append(vocab.setdefault(x, len(vocab)))
    n = len(titles)
    mat = sparse.csr_matrix((np.ones(len(rows), dtype='i'), (rows, cols)), shape=(n, len(vocab)))
    size = np.diff(mat.indptr)
    for start in range(0, n, 256):
        overlap = (mat[start:start + 256] @ mat.T).tocoo()
        a, b = start + overlap.row, overlap.col
        close = (b < a) & (5 * overlap.data >= 4 * (size[a] + size[b] - overlap.data))
        left.extend(a[close])
        right.extend(b[close])
    graph = sparse.csr_matrix((np.ones(len(left)), (left, right)), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def catalog():
    verify()
    with chdir(CROSS):
        edges, g = read('fit')
        expected = receipt('cross')['catalog']
    with chdir(SOURCE):
        tbl = pq.read_table(raw('products'), filters=US[:1],
                            columns=['product_id', 'product_title', 'product_color'])
        product = {p: ((t or '')[:500], c) for p, t, c in zip(*tbl.to_pydict().values(), strict=True)}
        check(len(product) == len(tbl), 'Duplicate product')
        tab = pq.read_table(raw('examples'), filters=US + [('split', '=', 'train')],
                            columns=['query_id', 'query', 'product_id', 'esci_label'])
    names, by = {}, defaultdict(dict)
    for i, q, p, y in zip(*tab.to_pydict().values(), strict=True):
        check(names.setdefault(i, q) == q and p not in by[i], 'Duplicated judgment')
        by[i][p] = GAINS[y]
    rectangles = [(i, j, a, b) for i, j, a, b in crossed(by, names)
                  if group(product[a][0]) != group(product[b][0])]
    qi = sorted({q for i, j, _, _ in rectangles for q in (i, j)})
    di = sorted({d for _, _, a, b in rectangles for d in (a, b)})
    pool = dict(query=[names[q] for q in qi], document=[product[d][0] for d in di])
    check(fingerprint(pool) == expected, 'Cross catalog mismatch')
    used = np.unique(edges[:, :2])
    docs = np.unique(edges[:, 2:])
    judged = {q: by[qi[q]] for q in used}
    extra = sorted(set().union(*(row.keys() for row in judged.values())) - set(di))
    all_ids = di + extra
    fam = families([product[d][0] for d in all_ids], [product[d][1] for d in all_ids])
    forbidden = np.setdiff1d(np.arange(len(di)), docs)
    keep = ~np.isin(fam, fam[forbidden])
    # Existing crossed questions remain intact. Only additional supervision is filtered.
    indices = {key: i for i, key in enumerate(all_ids)}
    rows = []
    for q, values in judged.items():
        for key, label in values.items():
            i = indices[key]
            if keep[i]:
                rows.append((q, i, label))
    return (edges, g, np.asarray(rows), fam, len(di), [product[d][0] for d in extra],
            pool['query'], pool['document'])


def comparisons(rows, family):
    grouped = defaultdict(list)
    for q, d, label in rows:
        grouped[int(q)].append((int(d), label))
    pairs = []
    for q, items in sorted(grouped.items()):
        for (a, y), (b, z) in combinations(sorted(items), 2):
            if y != z and family[a] != family[b]:
                pairs.append((q, a, b) if y > z else (q, b, a))
    return np.array(pairs, dtype='i').reshape(-1, 3)


def assignment(family, seed):
    return np.random.default_rng(seed).integers(3, size=family.max() + 1)[family]


def sides(e, bucket):
    return np.where(bucket[e[:, -2]] == bucket[e[:, -1]], bucket[e[:, -2]], -1)


def covered(e, side, queries, bins, k):
    use = side == k
    for i in range(3):
        if i != k:
            use &= np.isin(e[:, :2], queries[bins == i]).all(1)
    return use


def inventory():
    e, g, rows, fam, size, extra, _, _ = catalog()
    p = comparisons(rows, fam)
    q = e[:, :2].ravel()
    print('Cross, extra, families, judgments, pairs:', size, len(extra), len(np.unique(fam)), len(rows), len(p))
    data = dict(edges=e, g=g, rows=rows, family=fam, pairs=p)
    for key in ('cross', 'existing', 'all'):
        counts = []
        for seed in range(11300, 11304):
            b = assignment(fam, seed)
            s = sides(e, b)
            subset = p if key == 'all' else p[(p[:, 1:] < size).all(1)]
            ids, pool = (q, np.repeat(s, 2)) if key == 'cross' else (subset[:, 0], sides(subset, b))
            for k in range(3):
                mask = covered(e, s, ids, pool, k)
                counts.append((mask.sum(), len(np.unique(g[mask]))))
        print(key, np.mean(counts, axis=0))
    path = DATA / 'splits.npz'
    check(not path.exists(), 'Already prepared')
    np.savez_compressed(path, **data)
    bind(OUT / 'inventory.json', dict(parent=PARENT, sha=digest(path), size=size, extra=len(extra),
                                      code=digest(Path(__file__)), titles=fingerprint(extra)))


if __name__ == '__main__':
    inventory()
