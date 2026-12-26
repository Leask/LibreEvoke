"""Text-only evidence extraction; no test judgments or model searches."""

from contextlib import chdir
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq

from l1_encode import bind, check, digest
from l12_witness import source
from l14_data import US, bounds, inputs, raw
from l14_features import words
from l15_slates import DATA, LEGACY, OLD, OUT, receipt
from l16_pool import sources
from l17_teacher import LIMIT, SHIFT
from l17_train import PAIRS

PREV = Path('../utility-v17')
PANELS = ('fit', 'eval', 'wands', 'trec')
PRIOR = '12e6853622e70fa6e00cba86f0d46f21708e9c721c09213b9ed4a4f9a0570c47'


def grams(token):
    value = '^' + token + '$'
    return {value[i:i + 3] for i in range(len(token))}


def number(token):
    return any(c.isdigit() for c in token)


def features(q, text):
    """Soft per-token alignment, ordered spans, number + neighbor context."""
    d = words(text)
    g = {t: grams(t) for t in set(d)}
    best, delta = [], []
    for token in q:
        if token in g:
            s = 1.
        else:
            a = grams(token)
            s = max((2. * len(a & b) / (len(a) + len(b)) for b in g.values()), default=0.)
        best.append(s)
        delta.append(s if s < 1. else 0.)
    near = set()
    for i, token in enumerate(d):
        near.update((token, t) for t in d[i + 1:i + 4])
    adj = set(zip(q, q[1:]))
    numeric = {(a, b) for a, b in adj if number(a) or number(b)}
    joined = ''.join(d)
    phrase = ''.join(q)
    return [sum(best) / max(1, len(q)), min(best, default=0.), max(delta, default=0.),
            sum(t >= .6 for t in best) / max(1, len(q)), bool(phrase and phrase in joined),
            len(adj & near) / max(1, len(adj)), len(numeric & near) / max(1, len(numeric)),
            sum(number(t) and t in g for t in q) / max(1, sum(map(number, q)))]


def field(q, text, title):
    d = words(text)
    a, b = set(q), set(d)
    overlap = a & b
    denom = max(1, len(a))
    pairs = set(zip(q, q[1:]))
    hits = pairs & set(zip(d, d[1:]))
    return [len(overlap) / denom, len(overlap - title) / denom,
            len(hits) / max(1, len(pairs)), bool(a and a <= b),
            bool(b and b <= a), any(map(number, overlap))]


def catalog(db, ids):
    columns = ['product_id', 'product_brand', 'product_color', 'product_bullet_point']
    chosen = {db['pids'][k]: int(k) for k in np.unique(ids)}
    table = pq.ParquetFile(raw('products'))
    result = {}
    for batch in table.iter_batches(columns=['product_locale', *columns],
                                    batch_size=8192, use_threads=False):
        for locale, pid, brand, color, bullet in zip(*(c.to_pylist() for c in batch.columns)):
            if locale == US[0][-1] and pid in chosen:
                key = chosen[pid]
                check(key not in result, 'Catalog identity')
                result[key] = (brand or '', color or '', (bullet or '')[:800])
    check(len(result) == len(chosen), 'Catalog coverage')
    return result


def slates(name):
    if name == 'fit':
        with chdir(SHIFT):
            path = DATA / 'fit.npz'
            check(digest(path) == receipt('data')['sha']['fit'], 'FIT drift')
            with np.load(path) as z:
                return z['ids'][:LIMIT]
    with chdir(PREV):
        path = DATA / f'{name}-predictions.npz'
        check(digest(OUT / 'audit.json') == PRIOR, 'Audit drift')
        check(digest(path) == receipt('audit')['panels'][name]['sha'], 'Replay drift')
        with np.load(path) as z:
            return z['ids']


def texts(name, ids):
    if name == 'trec':
        with chdir(PAIRS):
            q, d, _ = sources()
        return [r['query'] for r in q], d, None
    if name == 'wands':
        with chdir(LEGACY):
            src = source('wands')
        return [i['text'] for i in src['query']], [i['text'] for i in src['document']], None
    with chdir(OLD):
        db = inputs()
        rows = list(bounds(name))[:len(ids)]
        return [db['q'][i] for i in rows], db['d'], catalog(db, ids)


def build(name):
    ids = slates(name)
    check(ids.min() >= 0 and ids.shape[1] == 20, 'Shortlist')
    queries, docs, extra = texts(name, ids)
    local, attributes, bullets, slices = [], [], [], []
    start = time.monotonic()
    for query, row in zip(queries, ids, strict=True):
        q = words(query)
        local.append([features(q, docs[j]) for j in row])
        slices.append([len(q) <= 2, any(map(number, q))])
        if extra is not None:
            fields, points = [], []
            for j in row:
                brand, color, bullet = extra[j]
                title = set(words(docs[j]))
                fields.append(field(q, brand, title) + field(q, color, title))
                points.append(field(q, bullet, title))
            attributes.append(fields)
            bullets.append(points)
    values = dict(local=np.array(local, 'f'), slices=np.array(slices), ids=ids)
    if extra is not None:
        values.update(attributes=np.array(attributes, 'f'), bullets=np.array(bullets, 'f'))
    dest = DATA / f'{name}-features.npz'
    elapsed = time.monotonic() - start
    check(not dest.exists(), 'Existing features')
    np.savez_compressed(dest, **values)
    return dict(sha=digest(dest), n=len(ids), seconds=elapsed)


if __name__ == '__main__':
    info = {}
    for key in PANELS:
        info[key] = build(key)
        print(key, info[key])
    bind(OUT / 'features.json', dict(code=digest(Path(__file__)), previous=PRIOR, files=info))
