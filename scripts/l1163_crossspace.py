"""Native contrast and crossed Gram alignments on identical rectangles."""

from pathlib import Path

import numpy as np

from l1_encode import check, digest
from l110_fresh import fingerprint
from l131_dense import CHUNK, stages
from l133_run import PARENT
from l1162_pairkernel import DRAWS, SEED, average, compress, statistic, unit

ROOT = Path('../dense-v131')
DELTA = ('DS-SS', 'SD-SS', 'DD-SS', 'DD-SD', 'DD-DS')
ARMS = ('SS', 'SD', 'DS', 'DD', 'localS', 'localD', *DELTA)


def normalize(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, n, out=np.zeros_like(x), where=n > 1.e-12)


def cached(db, original, keys):
    import json

    path = ROOT / 'results/dual.json'
    check(digest(path) == PARENT, 'WeMM receipt')
    files = dict(json.loads(path.read_text())['files'])
    endpoints = np.unique(db['dual'])
    tables = []
    for j, role in enumerate(('query', 'document')):
        ids, inv = np.unique(original[:, j], return_inverse=True)
        check(np.array_equal(inv, keys[:, j]), 'Reindexing')
        # Zero rows are never scored. Only the opposing panel was encoded here.
        table = np.zeros((len(ids), 4096), dtype='f')
        for level, panel in enumerate(stages(db, original, 1)):
            for offset in range(0, len(panel[j]), CHUNK):
                batch = panel[j][offset:offset + CHUNK]
                name = f'{role}-{level}-{offset:05d}'
                ref = ROOT / 'results' / (name + '.json')
                archive = ROOT / 'data' / (name + '.npz')
                check(files.pop(name) == digest(ref), 'WeMM shard receipt')
                info = json.loads(ref.read_text())
                check(info['sha'] == digest(archive) and info['keys'] == fingerprint(batch.tolist()), 'WeMM shard')
                with np.load(archive, allow_pickle=False) as arrays:
                    check(np.array_equal(batch, arrays['ids']), 'Shard order')
                    table[np.searchsorted(ids, batch)] = arrays['x']
        used = table[np.unique(keys[endpoints, j])]
        check(np.allclose(np.linalg.norm(used, axis=1), 1., atol=1.e-6), 'Missing vectors')
        tables.append(table)
    check(not files, 'Unexpected shard')
    s = np.full(len(keys), np.nan)
    for start in range(0, len(endpoints), 512):
        take = endpoints[start:start + 512]
        a, b = keys[take].T
        s[take] = np.einsum('ij,ij->i', tables[0][a].astype(float), tables[1][b].astype(float))
    sides = s[db['dual'][:, ::2]] > s[db['dual'][:, 1::2]]
    check(sides.all(1).sum() == 3066 and sides.sum() == 16860, 'WeMM replay')
    return tables


def dense_directions(keys, rows, pairs, tables):
    q, d = tables
    query = normalize(q.astype(float))
    a, b = pairs.T
    x = normalize(query[a] - query[b])
    u, v = keys[rows[:, ::2], 0].T
    order, index, counts = np.unique(np.sort(np.c_[u, v], axis=1), axis=0,
                                      return_inverse=True, return_counts=True)
    check(np.array_equal(pairs, order), 'Query pair order')
    winner = keys[rows[:, ::2], 1]
    out = np.zeros((len(pairs), d.shape[1]))
    for start in range(0, len(rows), 256):
        sl = slice(start, start + 256)
        da, db = winner[sl].T
        direction = normalize(normalize(d[da].astype(float)) - normalize(d[db].astype(float)))
        sign = np.where(u[sl] < v[sl], 1., -1.)
        np.add.at(out, index.ravel()[sl], sign[:, None] * direction)
    return x, out / counts[:, None]


def sparse_directions(q, pairs, delta):
    query = unit(q)
    a, b = pairs.T
    return unit(query[a] - query[b]), delta


def grams(x, y):
    if isinstance(x, np.ndarray):
        return x @ x.T, y @ y.T, np.einsum('ij,ij->i', x, y)
    xx = (x @ x.T).toarray()
    yy = np.empty_like(xx)
    for i in range(0, len(x.indptr) - 1, 128):
        yy[i:i + 128] = (y[i:i + 128] @ y.T).toarray()
    return xx, yy, np.asarray(x.multiply(y).sum(1)).ravel()


def study(sparse, dense, groups, fold):
    space = dict(S=grams(*sparse), D=grams(*dense))
    pool, count = average(groups)
    signs = np.random.default_rng(SEED + fold).choice([-1., 1.], size=(DRAWS, len(count)))
    obs, null = {}, {}
    for a, (xx, _, local) in space.items():
        mean = pool @ local
        obs['local' + a] = np.r_[mean.mean(), (mean.sum() - mean) / (len(mean) - 1)]
        null['local' + a] = signs @ mean / len(mean)
        for b, (_, yy, _) in space.items():
            obs[a + b], null[a + b] = statistic(
                compress(pool, xx * yy), compress(pool, xx * xx), compress(pool, yy * yy), signs)
    for data in (obs, null):
        for label in DELTA:
            first, second = label.split('-')
            data[label] = data[first] - data[second]
    results = {}
    for name in ARMS:
        v = obs[name]
        limit = np.quantile(null[name], .95)
        worst = v[1:].min()
        results[name] = dict(alignment=float(v[0]), null95=float(limit), minimum=float(worst),
                             without_largest=float(v[1 + np.argmax(count)]),
                             passed=bool(v[0] > max(limit, 0.) and worst > 0.))
    archive = dict(obs=np.stack([obs[k] for k in ARMS]), null=np.stack([null[k] for k in ARMS]))
    return results, archive
