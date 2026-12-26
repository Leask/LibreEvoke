"""Frozen retrieval and label-independent L1.5 features."""

from collections import Counter
from contextlib import chdir
import json
from pathlib import Path
import time

import numpy as np
from scipy import sparse

from l1_encode import bind, check, digest
from l11_metrics import lexical as bm25, top
from l12_features import load
from l12_witness import source
from l13_data import paired
from l13_scores import D, SIZE, features, read, slate, standardize
from l14_data import bounds, grades, inputs
from l14_features import atoms, augment, lexical, words

OLD = Path('../evidence-v14')
LEGACY = Path('../rank-v12')
OUT = Path('results')
DATA = Path('data')
LOCK = 'f3b79d4b27d9546a61911bc0d71c45843523afd34a5cd81dbcf99d8297857199'


def receipt(name):
    return json.loads((OUT / (name + '.json')).read_text())


def local_view(ds):
    """Change only the MLP score features, not the base or allowed set."""
    x = np.zeros_like(ds['x'])
    for i, row in enumerate(ds['x']):
        valid = ds['ids'][i] >= 0
        x[i, valid] = features(*(standardize(row[valid, j]) for j in (0, 1)))
    return dict(ds, x=x)


def evidence(queries, docs, q, d, ids):
    check(len(queries) == q.shape[0] == len(ids), 'Query order')
    counts = Counter(t for doc in docs for t in set(words(doc)))
    vocab = {w for query in queries for w in words(query)}
    idf = {t: np.log((len(docs) + 1.) / (.5 + counts[t])) for t in vocab}
    rows = []
    for i, cols in enumerate(ids):
        check(len(set(cols)) == SIZE and 0 <= min(cols) and max(cols) < len(docs),
              'Shortlist identity')
        t, x = zip(*(lexical(queries[i], docs[j], idf) for j in cols))
        a, b = q.indptr[i:i + 2]
        signal = atoms(q.data[a:b], d[cols][:, q.indices[a:b]].toarray())
        rows.append((augment(t), augment(x), augment(signal)))
    return {key: np.stack(v) for key, v in zip(('t', 'xtra', 'a'), zip(*rows))}


def retrieved(queries, docs, q, d, lq, ld, transpose):
    ids, x, start = [], [], []
    for a in range(0, len(queries), 64):
        scores = (q[a:a + 64] @ transpose).toarray()
        candidates = top(scores)
        rows = np.repeat(np.arange(a, a + len(scores)), candidates.shape[1])
        bm = paired(lq, ld, rows, candidates.ravel()).reshape(candidates.shape)
        for v, cols, b in zip(scores, candidates, bm):
            take, feat, base = slate(standardize(v[cols]), standardize(b), cols)
            ids.append(cols[take])
            x.append(feat)
            start.append(base)
        if a % 1024 == 0:
            print('retrieved', a, len(queries), flush=True)
    ds = dict(ids=np.stack(ids), x=np.stack(x).astype('f'), start=np.stack(start).astype('f'))
    ds.update(evidence(queries, docs, q, d, ds['ids']))
    return ds


def save(name, ds):
    path = DATA / (name + '.npz')
    check(not path.exists(), 'Existing data: ' + name)
    np.savez(path, **ds)
    return digest(path)


def prepare():
    started = time.monotonic()
    check(digest(OLD / OUT / 'lock.json') == LOCK, 'Original model lock')
    design = Path(__file__).with_name('l1-5-shift.md')
    bind(OUT / 'source.json', dict(lock=LOCK, code=digest(Path(__file__)),
                                   protocol=digest(design)))
    with chdir(OLD):
        db = inputs()
        parts = receipt('data')['parts']
        for name, sha in parts.items():
            check(digest(DATA / name) == sha, name)
        q, d = [sparse.vstack([sparse.load_npz(DATA / k) for k in sorted(parts)
                               if k.startswith(role)]).tocsr() for role in ('query', 'document')]
    lq, ld = bm25([dict(text=t) for t in db['q']], [dict(text=t) for t in db['d']])
    transpose = d.T.tocsr()
    hashes = {}
    for split in ('fit', 'eval'):
        ix = list(bounds(split))
        ds = retrieved([db['q'][i] for i in ix], db['d'], q[ix], d, lq[ix], ld, transpose)
        hashes[split] = save(split, ds)
        print(split, 'ready', round(time.monotonic() - started, 1))
    del q, d, transpose, lq, ld
    with chdir(LEGACY):
        db = source('wands')
        q, d = [load('wands', role)[0] for role in ('query', 'document')]
    with chdir(OLD):
        ids = read('wands')['ids']
    extra = evidence([i['text'] for i in db['query']], [i['text'] for i in db['document']],
                     q, d, ids)
    hashes['wands'] = save('wands', dict(ids=ids, **extra))
    bind(OUT / 'data.json', dict(sha=hashes, seconds=time.monotonic() - started))


def attach(ds, docs, labels):
    gains = np.zeros(ds['ids'].shape)
    judged = np.zeros_like(gains, dtype=bool)
    ideal, total = [], []
    check(len(labels) == len(docs) == len(gains), 'Labels')
    for i, (cols, y) in enumerate(zip(docs, labels)):
        mapping = dict(zip(cols, y, strict=True))
        check(len(mapping) == len(cols), 'Repeated judgment')
        gains[i] = [mapping.get(k, 0.) for k in ds['ids'][i]]
        judged[i] = [k in mapping for k in ds['ids'][i]]
        total.append(np.count_nonzero(y))
        ideal.append(sum(w * v for w, v in zip(D[:10], sorted(y, reverse=True))))
    return dict(ds, gains=gains, judged=judged, ideal=np.array(ideal), total=np.array(total),
                domains=np.repeat('us', len(gains)), keys=np.arange(len(gains)))


def panel(name):
    if name != 'fit':
        check((OUT / 'lock.json').exists(), 'Freeze first')
    if name == 'given':
        from l14_rank import dataset
        with chdir(OLD):
            ds = dataset('eval')
        return dict(ds, judged=ds['ids'] >= 0)
    path = DATA / (name + '.npz')
    check(digest(path) == receipt('data')['sha'][name], 'Features')
    with np.load(path, allow_pickle=False) as z:
        ds = dict(z)
    if name == 'wands':
        with chdir(OLD):
            src = read('wands')
        check(np.array_equal(ds['ids'], src['ids']), 'WANDS shortlist')
        with np.load(LEGACY / DATA / 'wands.npz', allow_pickle=False) as z:
            cols = np.lexsort((z['ids'], -z['blend']), axis=1)[:, :SIZE]
            judged = np.take_along_axis(z['judged'], cols, 1)
        return dict(src, **ds, judged=judged)
    with chdir(OLD):
        db = inputs()
        labels = grades(db, name)
    return attach(ds, [db['docs'][i] for i in bounds(name)], labels)


if __name__ == '__main__':
    prepare()
