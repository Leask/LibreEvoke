"""Label-blind sparse retrieval restricted to the two human judgment pools."""

import json
from pathlib import Path
import time

import numpy as np

from l1_encode import bind, check, digest, load_encoder
from l11_metrics import lexical
from l12_witness import idle
from l13_data import paired
from l13_scores import slate, standardize
from l15_slates import DATA, OUT, attach, evidence, receipt


def read(name):
    path = DATA / (name + '.json')
    check(digest(path) == receipt('trec')['files'][path.name], 'TREC checksum')
    return json.loads(path.read_text())


def sources():
    docs = {}
    for i in range(9):
        docs.update(read(f'passages-{i}')['docs'])
    keys = sorted(docs, key=int)
    indices = {k: i for i, k in enumerate(keys)}
    rows = read('topics')
    cols = [[indices[k] for k in row['ids']] for row in rows]
    return rows, [docs[k] for k in keys], cols


def build():
    import torch
    from l14_data import vectors

    idle()
    start = time.monotonic()
    rows, docs, members = sources()
    questions = [r['query'] for r in rows]
    check(len(questions) == len(set(questions)) == 97, 'Duplicate question')
    bind(OUT / 'encoding.json', dict(data=digest(OUT / 'trec.json'), code=digest(Path(__file__))))
    encoder, lengths, _ = load_encoder('slideon', Path('../models'))
    for role, strings in [('query', questions), ('document', docs)]:
        longest = max(max(lengths(strings[i:i + 512], role)) for i in range(0, len(strings), 512))
        print(role, len(strings), longest)
        check(longest <= 8192, 'Unexpected text length')
    q, d = vectors(questions, 'query', encoder), vectors(docs, 'document', encoder)
    lq, ld = lexical([dict(text=s) for s in questions], [dict(text=s) for s in docs])
    ids, features, starts = [], [], []
    for i, cols in enumerate(members):
        a = np.asarray(cols)
        rid = np.full(len(cols), i)
        score = paired(q, d, rid, a)
        take = np.lexsort((a, -score))[:100]
        b = paired(lq, ld, rid[take], a[take])
        ix, x, base = slate(standardize(score[take]), standardize(b), a[take])
        ids.append(a[take][ix])
        features.append(x)
        starts.append(base)
    extra = evidence(questions, docs, q, d, ids)
    dest = DATA / 'trec.npz'
    check(not dest.exists(), 'Existing TREC inputs')
    np.savez(dest, ids=np.stack(ids), x=np.stack(features).astype('f'),
             start=np.stack(starts).astype('f'), **extra)
    bind(OUT / 'pool.json', dict(sha=digest(dest), seconds=time.monotonic() - start,
                                 peak_mib=torch.cuda.max_memory_allocated() / 2**20))


def external():
    check((OUT / 'lock.json').exists(), 'No holdout before freeze')
    path = DATA / 'trec.npz'
    check(digest(path) == receipt('pool')['sha'], 'Pool checksum')
    rows, _, cols = sources()
    labels = read('held-grades')
    with np.load(path, allow_pickle=False) as z:
        ds = attach(dict(z), cols, [np.asarray(v) for v in labels])
    check(ds['judged'].all(), 'Unjudged TREC candidate')
    ds['total'] = np.array([sum(k >= 2 for k in y) for y in labels])
    ds['year'] = np.array([r['year'] for r in rows])
    return ds


if __name__ == '__main__':
    build()
