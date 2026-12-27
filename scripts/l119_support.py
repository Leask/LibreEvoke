"""Post-hoc feasibility of direct dual labels, without fitting on B."""

from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT
from l117_steps import BLOCKS, FOLDS, partition, pools, proposal
from l118_sign import observe
from l119_audit import pivot
from l119_residual import VIEWS
from l119_run import SEEDS, checked
from l119_score import verify

AUDIT = 'ea3c553a2fb3012cdf9ce0b073f19ed8f9cd2357f97472be29da14eead101692'
COHORTS = ('any', 'challenge', 'quiet', 'ordinary_proxy')


def support(f, ix, move, active):
    """A T label exists only if a unilateral sign change matters to both wins."""
    up, down, m = move
    side = (2 * ix[:, None] + [0, 1]).ravel()
    row = f['row'][side]
    q = f['q']
    x = f['x'][side] / q[row]
    a = np.arange(len(row))
    shift = (x[a, up[row]] - x[a, down[row]]) * m[row]
    margin = np.einsum('ij,ij->i', x, q[row]) + f['alpha'] * f['lex'][ix].ravel()
    hit = np.column_stack([margin > 0., margin + shift > 0., margin - shift > 0.])
    _, save, harm, _ = pivot(row, hit, active)
    return save - harm


def count(views, linked, block):
    """Collapse six rotations per query, remove a full linked block."""
    y = np.stack(views)
    out = np.zeros((FOLDS, y.shape[1], 4), int)
    for k in range(FOLDS):
        for j, labels in enumerate(y.transpose(1, 0, 2)):
            seen = (labels != 0).any(0) & (block != k)
            pos = ((labels > 0).any(0) & seen).sum()
            neg = ((labels < 0).any(0) & seen).sum()
            out[k, j] = seen.sum(), len(np.unique(linked[seen])), pos, neg
    return out


def targets(db, split, held):
    ids = db['edges'][:, 2:]
    family = db['family']
    support_ids = db['pairs'][split, 1:]
    available = np.zeros(len(family), bool)
    available[support_ids.ravel()] = True
    take = np.flatnonzero(available[ids].all(1))
    check(not np.intersect1d(family[ids[take]], held).size, 'Held-out T overlap')
    return take


def census(f, db, data, split, held):
    linked = f['links'][f['group']]
    actions = [proposal(data, ix) for ix in split]
    edges = [targets(db, ix, held) for ix in split]
    views = []
    for a, b, t in VIEWS:
        move = actions[a]
        obs = observe(data, split[b], move)
        active = (move[2] > 0.) & (obs['count'] > 0)
        y = support(f, edges[t], move, active)
        proxy = observe(data, split[t], move)['n'] > 0
        views.append(np.stack([y, y * (obs['v'] > obs['u']), y * (obs['n'] == 0),
                               (proxy & active).astype(int)]))
    return count(views, linked, f['block'])


def summary(counts):
    result = {}
    for k, name in enumerate(COHORTS):
        v = counts[:, k]
        valid = (v[:, 0] >= 10) & (v[:, 1] >= 3)
        if name != 'ordinary_proxy':
            valid &= (v[:, 2] > 0) & (v[:, 3] > 0)
        result[name] = dict(mean=v.mean(0).tolist(), median=np.median(v, 0).tolist(),
                            sufficient=int(valid.sum()), folds=len(v))
    return result


def main():
    verify()
    path = OUT / 'support.json'
    check(not path.exists() and digest(OUT / 'audit.json') == AUDIT, 'Audit drift')
    f, db, data = checked()
    groups = np.unique(f['group'])
    largest = np.bincount(f['links'][groups]).argmax()
    k = np.unique(f['block'][f['links'][f['group']] == largest])
    check(len(k) == 1, 'Fragmented block')
    results = []
    for seeds in SEEDS:
        counts = []
        for seed in seeds:
            bucket, owner = partition(db, seed)
            for i, pair in enumerate(BLOCKS):
                split = tuple(pools(db, bucket, owner, seed, i))
                held = db['family'][np.isin(bucket, pair)]
                counts.append(census(f, db, data, split, held))
            print('Counted', seed)
        v = np.stack(counts)
        results.append(dict(largest=summary(v[:, k[0]]),
                            other=summary(np.delete(v, k, axis=1).reshape(-1, len(COHORTS), 4))))
    bind(path, dict(code=digest(Path(__file__)), audit=AUDIT, batches=results,
                    fields=['queries', 'linked', 'positive', 'negative']))


if __name__ == '__main__':
    main()
