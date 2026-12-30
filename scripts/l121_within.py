"""Does the ordinary vote gradient survive conditioning on query identity?"""

from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l114_score import read
from l117_steps import BLOCKS, partition
from l118_gap import ordinary
from l120_score import general
from l121_run import SEEDS, inputs
from l121_score import verify
from l121_supply import lock


def center(x, n, ids):
    """Remove stratum means with each sensitive B comparison weighted once."""
    _, group = np.unique(ids, axis=0, return_inverse=True)
    group = group.ravel()
    mean = np.bincount(group, n * x) / np.bincount(group, n)
    return x - mean[group]


def slope(x, wins, n, ids, links, largest):
    check((n > 0).all() and (wins <= n).all() and (wins >= 0).all(), 'Invalid counts')
    dx = center(x, n, ids)
    dy = center(wins / n, n, ids)
    names, index = np.unique(links, return_inverse=True)
    xy = np.bincount(index, n * dx * dy)
    xx = np.bincount(index, n * dx * dx)
    live = xx > 1.e-10
    check(live.sum() > 1, 'No independent variation')
    # Resample informative linked groups, not comparisons or resplits.
    rng = np.random.default_rng(12121)
    idx = rng.choice(np.flatnonzero(live), (4000, int(live.sum())))
    draws = xy[idx].sum(1) / xx[idx].sum(1)
    keep = names != largest
    return dict(beta=float(xy.sum() / xx.sum()), outside=float(xy[keep].sum() / xx[keep].sum()),
                ci=np.quantile(draws, [.025, .975]).tolist(), groups=int(live.sum()),
                concentration=float(xx.max() / xx.sum()),
                queries=len(np.unique(ids[np.abs(dx) > 1.e-10, 0])))


def analyse(f, db, data, j, files, parent):
    parts = []
    mask = ordinary(db)
    pair_db = dict(family=db['family'], edges=np.column_stack([db['pairs'][:, 0], db['pairs']]))
    for rep, seed in enumerate(SEEDS[j]):
        owner = partition(pair_db, seed)[1]
        for k in range(len(BLOCKS)):
            i = (j * len(SEEDS[j]) + rep) * len(BLOCKS) + k
            path = OUT / f'wide-{i}.npz'
            check(digest(path) == files[path.name], 'Supply drift')
            d = read(path)
            n, forward = general(data, np.flatnonzero(mask & (owner == k)), d)
            q = np.flatnonzero((d['depth'] == 4) & (n > 0))
            votes = (d['y'][q] > 0).cumsum(axis=1)[:, [0, 1, 3]]
            parts.append(np.column_stack([q, d['up'][q], d['down'][q], d['mass'][q],
                                          n[q], n[q] - forward[q], votes]))
    panel = np.vstack(parts)
    q = panel[:, 0].astype(int)
    n, wins = panel[:, 4:6].T
    links = f['links'][f['group'][q]]
    # Same largest ordinary linked group as the fixed ordinary summary.
    main = read(OUT / f'panel-{j}.npz')
    labels = f['links'][np.flatnonzero(main['gen_total'] > 0)]
    largest = np.bincount(labels).argmax()
    check(np.sum(labels == largest) == parent['ordinary']['largest'], 'Wrong largest group')
    out = {}
    for k, x in zip((1, 2, 4), panel[:, 6:].T):
        bins = []
        for v in range(k + 1):
            take = x == v
            a = int(wins[take].sum())
            b = int(n[take].sum()) - a
            if k == 4:
                check(parent['outcomes'][f'n4_{v}'][1:3] == [a, b], 'Conditional drift')
            bins.append([a, b])
        row = dict(bins=bins)
        for name, ids in [('query', panel[:, :1]), ('action', panel[:, :4])]:
            row[name] = slope(x / k, wins, n, ids, links, largest)
        out[k] = row
    return dict(queries=len(np.unique(q)), groups=len(np.unique(links)), rows=len(q), depths=out)


def main():
    path = OUT / 'within.json'
    check(not path.exists(), 'Existing conditional analysis')
    verify()
    sel = receipt('supply-selection')
    check(lock() == receipt('supply-lock') and sel['lock'] == digest(OUT / 'supply-lock.json'), 'Lock')
    check(receipt('supply')['source'] == digest(OUT / 'supply-selection.json'), 'Selection')
    check(receipt('stop')['source'] == digest(OUT / 'supply.json'), 'Parent')
    f, db, data = inputs()
    batches = [analyse(f, db, data, j, sel['files'], b)
               for j, b in enumerate(receipt('supply')['batches']['wide'])]
    bind(path, dict(source=digest(OUT / 'stop.json'), code=digest(Path(__file__)), batches=batches))


if __name__ == '__main__':
    main()
