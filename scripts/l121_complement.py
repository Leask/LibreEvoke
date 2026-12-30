"""Conditional sign shuffles retaining pair reuse and T/B exclusion."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l114_score import read
from l117_steps import BLOCKS, partition
from l118_gap import ordinary
from l121_run import SEEDS, inputs
from l121_score import verify
from l121_supply import lock


def contrasts(t, b, labels, rng, draws):
    """Each row is a B comparison and the corresponding ordered T prefix."""
    check(not (t == b[:, None]).any(), 'Pair reused across roles')
    z = np.repeat(labels[None, :], draws + 1, axis=0)
    # Shuffle each distinct preference once, then reuse it in every fold.
    z[1:] = rng.permuted(z[1:], axis=1)
    y = z[:, b].astype(float)
    y -= y.mean(axis=1, keepdims=True)
    out = []
    for k in (1, 2, 4):
        x = z[:, t[:, :k]].mean(axis=2)
        x -= x.mean(axis=1, keepdims=True)
        out.append(np.array([(x * y).sum(1), (x * x).sum(1)]))
    return np.array(out)


def record(groups, data, db, d, ix):
    row = data['row'][ix]
    shift = d['mass'][row] * (data['x'][ix, d['up'][row]] - data['x'][ix, d['down'][row]])
    plus = data['gap'][ix] + shift > 0.
    minus = data['gap'][ix] - shift > 0.
    take = (d['depth'][row] == 4) & (plus != minus)
    for q, b, value in zip(row[take], ix[take], minus[take]):
        action = q, d['up'][q], d['down'][q], d['mass'][q]
        rows = np.r_[d['rows'][q], b]
        ids = np.sort(db['pairs'][rows, 1:], axis=1)
        groups[action].append((ids, np.r_[d['y'][q] > 0, value]))


def experiment(folds, parent, seed, draws=999):
    rng = np.random.default_rng(seed)
    total = np.zeros((3, 2, draws + 1))
    overlap = 0
    for observations in folds.values():
        if len(observations) < 2:
            continue
        ids, signs = (np.array(v) for v in zip(*observations))
        _, first, codes = np.unique(ids.reshape(-1, 2), axis=0, return_index=True, return_inverse=True)
        labels = signs.ravel()[first]
        codes = codes.reshape(signs.shape)
        check(np.array_equal(labels[codes], signs), 'Pair label drift')
        if np.intersect1d(codes[:, :4], codes[:, -1]).size:
            overlap += 1
        if labels.min() == labels.max():
            continue
        total += contrasts(codes[:, :4], codes[:, -1], labels, rng, draws)
    stats = {}
    for k, (xy, xx) in zip((1, 2, 4), total):
        check((xx > 0).all(), 'No variation')
        obs = xy[0] / xx[0]
        check(abs(obs - parent['depths'][str(k)]['action']['beta']) < 1.e-9, 'Slope drift')
        sims = xy[1:] / xx[1:]
        stats[k] = dict(observed=float(obs), mean=float(sims.mean()),
                        range95=np.quantile(sims, [.025, .975]).tolist(),
                        below=int((sims < obs).sum()))
    return dict(actions=len(folds), overlap=overlap, depths=stats)


def main():
    path = OUT / 'complement.json'
    check(not path.exists(), 'Existing control')
    verify()
    sel = receipt('supply-selection')
    check(lock() == receipt('supply-lock') and sel['lock'] == digest(OUT / 'supply-lock.json'), 'Lock')
    check(receipt('supply')['source'] == digest(OUT / 'supply-selection.json'), 'Selection')
    parent = receipt('within')
    check(parent['code'] == digest(Path(__file__).with_name('l121_within.py')), 'Estimator drift')
    _, db, data = inputs()
    mask = ordinary(db)
    pair_db = dict(family=db['family'], edges=np.column_stack([db['pairs'][:, 0], db['pairs']]))
    stats = []
    for j, seeds in enumerate(SEEDS):
        groups = defaultdict(list)
        for rep, seed in enumerate(seeds):
            owner = partition(pair_db, seed)[1]
            for k in range(len(BLOCKS)):
                i = (j * len(seeds) + rep) * len(BLOCKS) + k
                file = OUT / f'wide-{i}.npz'
                check(digest(file) == sel['files'][file.name], 'Supply drift')
                record(groups, data, db, read(file), np.flatnonzero(mask & (owner == k)))
        stats.append(experiment(groups, parent['batches'][j], 12190 + j))
        print(stats[-1])
    bind(path, dict(source=digest(OUT / 'within.json'), code=digest(Path(__file__)),
                    draws=999, seeds=[12190, 12191], batches=stats))


if __name__ == '__main__':
    main()
