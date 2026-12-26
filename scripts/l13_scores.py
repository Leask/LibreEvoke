"""L1.3 policy inputs and full-denominator metrics for fixed candidate sets."""

import json
from pathlib import Path

import numpy as np

from l1_encode import check, digest
from l13_data import DATA, OUT

SIZE = 20
D = np.zeros(SIZE)
D[:10] = 1. / np.log2(np.arange(2., 12.))
MIX = (0., 1. / 6, 1. / 3, .5, 2. / 3, 1.)
SEEDS = (41, 43, 47)


def standardize(x):
    return (x - x.mean()) / max(x.std(), 1.e-6)


def features(s, l):
    """Only two within-list standardized scores. No corpus or query identifiers."""
    def relative(v):
        u = (v - v.min()) / max(float(np.ptp(v)), 1.e-6)
        return u, float(np.mean(v == v.min())) * np.ones_like(v)

    sr, st = relative(s)
    lr, lt = relative(l)
    return np.stack([s, l, sr, lr, st, lt, s - l, abs(s - l), sr * lr, sr - lr,
                     np.ones_like(s) * np.mean(s * l),
                     np.ones_like(s) * np.mean(abs(s - l))], axis=1)


def slate(s, l, ids):
    check(len(np.unique(ids)) == len(s) == len(l) == len(ids), 'Candidate IDs')
    start = s + .2 * l
    ix = np.lexsort((ids, -start))[:SIZE]
    return ix, features(s, l)[ix], start[ix]


def pack(rows):
    n = len(rows)
    x = np.zeros((n, SIZE, 12), dtype='f')
    start = np.full((n, SIZE), -1000., dtype='f')
    ids = np.full((n, SIZE), -1, dtype='int64')
    gains = np.zeros((n, SIZE))
    ideal, total = np.zeros(n), np.zeros(n)
    for i, (s, l, docs, y, truth, count) in enumerate(rows):
        ix, f, base = slate(s, l, docs)
        size = len(ix)
        x[i, :size], start[i, :size] = f, base
        ids[i, :size], gains[i, :size] = docs[ix], y[ix]
        ideal[i] = D[:min(10, len(truth))] @ truth[:10]
        total[i] = count
    check(np.isfinite(x).all() and np.isfinite(start).all(), 'Bad features')
    return dict(x=x, start=start, ids=ids, gains=gains, ideal=ideal, total=total)


def read(split):
    if split not in ('fit', 'tune'):
        check((OUT / 'lock.json').is_file(), 'Must lock before evaluation')
    if split in ('fit', 'tune', 'hold'):
        src = DATA / f'{split}.npz'
        info = json.loads((OUT / 'data.json').read_text())
        check(digest(src) == info['files'][split]['sha'], 'ESCI binding')
        with np.load(src, allow_pickle=False) as f:
            t = dict(f)
        rows = []
        for a, b in zip(t['ptr'][:-1], t['ptr'][1:]):
            y = t['gains'][a:b]
            rows.append((standardize(t['semantic'][a:b]), standardize(t['bm'][a:b]),
                         t['ids'][a:b], y, np.sort(y)[::-1], np.count_nonzero(y)))
        ds = pack(rows)
        ds.update(keys=t['keys'], folds=t['fold'], domains=np.repeat('us', len(rows)))
    else:
        old = Path('../rank-v12')
        src = old / 'data' / f'{split}.npz'
        info = json.loads((old / 'results' / f'features-{split}.json').read_text())
        check(digest(src) == info['path'], 'L1.2 binding')
        with np.load(src, allow_pickle=False) as f:
            s, l = f['base'], f['p'][:, :, -3]
            blend = f['blend']
            ds = pack(list(zip(s, l, f['ids'], f['y'], f['ideal'], f['total'])))
            restore_blend(ds, f['ids'], blend)
            ds.update(keys=np.arange(len(s)), domains=f['domain'])
    return ds


def restore_blend(ds, ids, blend):
    # L1.2 standardized the standalone lexical slice separately from the
    # feature block. Float32 reductions can differ, so verify rank identity.
    take = np.lexsort((ids, -blend), axis=1)[:, :SIZE]
    check(np.isfinite(blend).all() and
          np.array_equal(ds['ids'], np.take_along_axis(ids, take, axis=1)),
          'L1.2 candidate or order mismatch')
    ds['start'] = np.take_along_axis(blend, take, axis=1)


def order(scores, ids):
    scores = np.where(ids >= 0, scores, -np.inf)
    check(np.isfinite(scores[ids >= 0]).all(), 'Invalid ranking')
    return np.lexsort((ids, -scores), axis=1)


def fixed(ds, mix):
    if mix == 1. / 6:
        return unchanged(ds)
    return order((1 - mix) * ds['x'][:, :, 0] + mix * ds['x'][:, :, 1], ds['ids'])


def unchanged(ds):
    return np.broadcast_to(np.arange(SIZE), ds['ids'].shape)


def metrics(ds, ranking):
    check(np.array_equal(np.sort(ranking, axis=1), unchanged(ds)), 'Lost candidate')
    check(np.array_equal(np.take_along_axis(ds['ids'] >= 0, ranking, axis=1),
                         ds['ids'] >= 0), 'Ranked padding')
    grades = np.take_along_axis(ds['gains'], ranking, axis=1)
    return np.column_stack(((grades @ D) / np.maximum(ds['ideal'], 1.e-10),
                            (grades[:, :10] > 0).sum(1) / np.maximum(ds['total'], 1)))


def mean(ds, values):
    valid = ds['ideal'] > 0
    domain = ds['domains']
    return np.mean([values[valid & (domain == k)].mean(0)
                    for k in np.unique(domain[valid])], axis=0)


def query_features(x, start, ids, proposal, ranking):
    """Gate can see a proposal but not its quality or query labels."""
    def gather(v):
        return np.take_along_axis(v, ranking, axis=1)

    delta = proposal - start
    cols = [x[:, 0, k] for k in (4, 5, 10, 11)]
    for v in (start, x[:, :, 0], x[:, :, 1], delta, abs(delta)):
        cols.extend([v[:, 0], v[:, 0] - v[:, 1], v[:, :5].mean(1), v[:, :5].std(1),
                     gather(v)[:, 0], (gather(v) - v) @ D])
    cols.extend([(ranking[:, 0] != 0).astype(float),
                 (ranking[:, :10] >= 10).mean(1),
                 abs(ranking - np.arange(SIZE)) @ D,
                 np.minimum((ids >= 0).sum(1), 10) / 10])
    return np.stack(cols, axis=1).astype('f')
