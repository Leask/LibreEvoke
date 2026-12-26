"""L1.3 fixed-pool ESCI scoring. Store scalar scores, not another document index."""

from collections import defaultdict
import hashlib
from pathlib import Path
import re
import time
import unicodedata

import numpy as np
from scipy import sparse

from l1_encode import MODELS, bind, check, digest, load_encoder, write_json
from l11_metrics import cut, lexical
from l12_witness import idle

DATA = Path('data')
OUT = Path('results')
SHA = {
    'examples': '4a735b693b4a424a6fc67f5be6e4c811495c488bbf66d02a602d308b2744263a',
    'products': '25124442d064d64b26f74082d6fa09438d679efc0c183cf28d19064a2b65a265',
}
GAINS = {'E': 1., 'S': .1, 'C': .01, 'I': 0.}


def group(text):
    tokens = re.findall(r'[^\W_]+', unicodedata.normalize('NFKC', text).casefold())
    return hashlib.sha256(' '.join(sorted(tokens)).encode()).hexdigest()


def assignment(key):
    value = int(key, 16)
    return value % 10, (value // 10) % 4


def prepare():
    import pyarrow.parquet as pq

    paths = {k: DATA / f'shopping_queries_dataset_{k}.parquet' for k in SHA}
    for name, path in paths.items():
        check(digest(path) == SHA[name], name)
    us = [('product_locale', '=', 'us')]
    pairs = pq.read_table(
        paths['examples'], columns=['query_id', 'query', 'product_id', 'esci_label'],
        filters=us + [('small_version', '=', 1), ('split', '=', 'train')])
    questions, products, labels = {}, set(), defaultdict(dict)
    for qid, text, pid, label in zip(*(c.to_pylist() for c in pairs.columns)):
        check(questions.setdefault(qid, text) == text and pid not in labels[qid],
              'Duplicate or inconsistent query')
        labels[qid][pid] = GAINS[label]
        products.add(pid)
    check(len(questions) == 20888 and len(pairs) == 419653, 'Unexpected ESCI version')
    titles = {}
    table = pq.read_table(paths['products'], columns=['product_id', 'product_title'],
                          filters=us)
    for pid, title in zip(*(c.to_pylist() for c in table.columns)):
        if pid in products:
            check(pid not in titles, 'Duplicate document')
            titles[pid] = (title or '')[:500]
    check(titles.keys() == products, 'Missing product')
    qids = sorted(questions)
    pids = {k: i for i, k in enumerate(sorted(products))}
    qs = [questions[i] for i in qids]
    ds = [titles[k] for k in pids]
    keys = [group(q) for q in qs]
    split, fold = np.array([assignment(k) for k in keys], dtype='i').T
    indices, y, offsets = [], [], [0]
    for i in qids:
        for pid in sorted(labels[i]):
            indices.append(pids[pid])
            y.append(labels[i][pid])
        offsets.append(len(y))
    dataset = dict(split=split, fold=fold, keys=np.array(keys),
                   ids=np.array(indices, 'i'), gains=np.array(y),
                   ptr=np.array(offsets, 'i'))
    print('Queries, titles, missing titles, buckets:', len(qs), len(ds), ds.count(''),
          np.bincount(split).tolist())
    return qs, ds, dataset


def paired(q, d, rows, cols):
    return np.asarray(q[rows].multiply(d[cols]).sum(axis=1)).ravel()


def encode(texts, role, model):
    order = np.argsort(list(map(len, texts)), kind='stable')
    pieces = []
    for i in range(0, len(texts), 16):
        a = model([texts[j] for j in order[i:i + 16]], role)
        check(np.isfinite(a).all(), 'Non-finite encoding')
        pieces.append(sparse.csr_matrix(a))
    x = sparse.vstack(pieces)[np.argsort(order)]
    return cut(x, 64 if role == 'query' else 384)


def score(qs, ds, ix, model):
    rows = np.repeat(np.arange(len(qs)), np.diff(ix['ptr']))
    cols = ix['ids']
    then = time.monotonic()
    lexical_q, lexical_d = lexical([dict(text=s) for s in qs], [dict(text=s) for s in ds])
    bm = np.zeros(len(rows), 'f')
    for a in range(0, len(rows), 8192):
        b = a + 8192
        bm[a:b] = paired(lexical_q, lexical_d, rows[a:b], cols[a:b])
    del lexical_q, lexical_d
    print('BM25 seconds', time.monotonic() - then)
    q = sparse.vstack([encode(qs[i:i + 1024], 'query', model)
                       for i in range(0, len(qs), 1024)])
    print('Queries ready', q.shape, time.monotonic() - then)
    result = np.full(len(rows), np.nan, dtype='f')
    for start in range(0, len(ds), 2048):
        path = DATA / f'shard-{start:06}.npy'
        where = np.flatnonzero((cols >= start) & (cols < start + 2048))
        if not path.exists():
            d = encode(ds[start:start + 2048], 'document', model)
            scores = paired(q, d, rows[where], cols[where] - start)
            tmp = path.with_suffix('.tmp.npy')
            np.save(tmp, scores)
            tmp.replace(path)
        result[where] = np.load(path, allow_pickle=False)
        if start % 16384 == 0:
            print(start, len(ds), round(time.monotonic() - then, 2))
    check(np.isfinite(result).all() and np.isfinite(bm).all(), 'Missing scores')
    return result, bm


def main():
    import torch

    idle()
    bind(OUT / 'data-bind.json', dict(source=digest(Path(__file__)), sha=SHA,
                                      slideon=MODELS['slideon']['sha256']))
    start = time.monotonic()
    qs, ds, index = prepare()
    idle()
    encoder, _, _ = load_encoder('slideon', Path('../models'))
    semantic, bm = score(qs, ds, index, encoder)
    info = dict(questions=len(qs), products=len(ds), pairs=len(bm), empty_titles=ds.count(''),
                seconds=time.monotonic() - start, peak_mib=torch.cuda.max_memory_allocated() / 2**20,
                files={}, product_overlap={})
    shared = set()
    for name, mask in [('fit', index['split'] < 7), ('tune', index['split'] == 7),
                       ('hold', index['split'] > 7)]:
        take = np.repeat(mask, np.diff(index['ptr']))
        ptr = np.r_[0, np.cumsum(np.diff(index['ptr'])[mask])]
        path = DATA / f'{name}.npz'
        ids = index['ids'][take]
        np.savez(path, ids=ids, ptr=ptr, keys=index['keys'][mask], fold=index['fold'][mask],
                 gains=index['gains'][take], semantic=semantic[take], bm=bm[take])
        info['files'][name] = dict(sha=digest(path), n=int(mask.sum()), pairs=len(ids),
                                   groups=len(set(index['keys'][mask])))
        if name == 'fit':
            shared = set(ids)
        else:
            info['product_overlap'][name] = len(shared.intersection(ids)) / len(set(ids))
    write_json(OUT / 'data.json', info)
    print(info)


if __name__ == '__main__':
    main()
