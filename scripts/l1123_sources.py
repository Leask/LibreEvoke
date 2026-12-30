"""Matched reference and preference experiments on historical FIT."""

from hashlib import sha256

import numpy as np

from l1_encode import check
from l156_response import bucket, stats
from l1116_masssplit import report

SEED = 112301
REPS = 3
N_REF = 4096
N_PAIRS = 24576
CELLS = ('AA', 'AB', 'BA', 'BB')


def sample(pool, n, fold, source, draw, factor):
    check(len(pool) >= n and len(np.unique(pool)) == len(pool), 'Short or repeated pool')
    rng = np.random.default_rng([SEED, fold, source, draw, factor])
    ids = np.sort(rng.choice(pool, n, replace=False))
    return ids, sha256(ids.astype('<i8').tobytes()).hexdigest()


def catalog(db, keys, target, source):
    blocks = db['block']
    use = (blocks != target) & ((blocks == 0) == source)
    rows = db['ordinary']
    idx = np.flatnonzero(use[rows[:, 0]])
    check(use[rows[idx]].all(), 'Mixed sources')
    return np.unique(keys[use, 1]), idx


def coverage(db, keys, rows):
    check(np.array_equal(keys[rows[:, 0], 0], keys[rows[:, 1], 0]), 'Split query')
    groups = db['group'][rows[:, 0]]
    return dict(n=len(rows), products=len(np.unique(keys[rows, 1])),
                queries=len(np.unique(keys[rows[:, 0], 0])),
                components=len(np.unique(groups)), links=len(np.unique(db['links'][groups])))


def design(d, ids, hit, n, target):
    row, atom, q, w = hit
    freq, mean = stats(d, ids)
    bins = np.searchsorted([.02, .20], freq, side='right')

    def encode(col, value):
        return (3 * bins[col] + bucket(value, mean[col])).astype(np.uint8)

    cells = encode(atom, w)
    x = np.bincount(row * 9 + cells, q.astype(float) * w, minlength=n * 9)
    return x.reshape(n, 9), encode(target.indices, target.data)


def excess(v, axis):
    """Keep the other factor fixed and average its six paired contrasts."""
    a, b = np.split(np.moveaxis(v.astype(float), axis, 0), 2, axis=0)
    check(a.shape == b.shape and len(a) > 1, 'Source draws')
    u = np.square(a.mean(0) - b.mean(0)).mean()
    va, vb = a.var(axis=0, ddof=1).mean(), b.var(axis=0, ddof=1).mean()
    within = va + vb
    signal = u - within / len(a)
    return [float(signal + within), float(within), float(signal)]


def compare(v):
    return {name: excess(v, axis) for axis, name in enumerate(('ref', 'labels'))}


def summary(cube, baseline, rows, groups, links):
    margins = cube[:, :, rows[:, ::2]] - cube[:, :, rows[:, 1::2]]
    win = (margins > 0.).all(-1)
    out = dict(margin=compare(margins), win=compare(win))
    repeated = cube.reshape(-1, len(baseline))
    values = {i: y for i, y in enumerate(repeated)}
    values['lexical'] = baseline
    tables = report(rows, groups[rows[:, 0]], links, values)
    arms = tables.pop('arms')
    tables['lexical'] = arms.pop('lexical')
    r = len(cube) // 2
    block = np.array(list(arms.values())).reshape(2, r, 2, r, 2, 3)
    tables['means'] = dict(zip(CELLS, block.mean((1, 3)).reshape(4, 2, 3).tolist(), strict=True))
    tables['wins'] = block[:, :, :, :, 0, 0].astype(int).tolist()
    return dict(tables, **out)


def evaluate(db, paired, take, scores, baseline):
    index = np.full(len(take), -1, int)
    index[take] = np.arange(take.sum())
    out = {}
    for name, panel in [('dual', db['dual']), ('agree', paired['agree'][0]), ('ordinary', db['ordinary'])]:
        rows = index[panel[take[panel[:, 0]]]]
        check(len(rows) and (rows >= 0).all(), 'Mixed target')
        out[name] = summary(scores[:, :, take], baseline[take], rows, db['group'][take], db['links'])
    return out


def dominance(all_folds, history):
    result = {}
    for k, t in all_folds.items():
        result[k] = {}
        for a, b in [('ref', 'labels'), ('labels', 'ref')]:
            def better(z):
                return z[a][2] > max(0., z[b][2])
            count = sum(better(h['slack'][k]['win']) for h in history.values())
            result[k][a] = dict(count=count, passed=bool(count >= 3 and better(t['win'])))
    return result
