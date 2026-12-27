"""Count distinct supervised comparisons in the acquisition replay."""

from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l117_steps import BLOCKS, partition, pools, proposal
from l118_sign import observe
from l120_acquire import SEEDS, screen
from l120_run import inputs

LOCK = '996320ae3860429220e81f07576740842e6d8f681e7e602b0a500eabe8ce591c'


def canonical(query, endpoints):
    return np.column_stack([query, np.sort(endpoints, axis=1)])


def inventory(db, data, split):
    first, second, t = split
    move = proposal(data, first)
    up, down, m = move
    obs = observe(data, second, move)
    row = data['row'][t]
    ids = db['pairs'][t, 1:]
    gap = data['gap'][t]
    shift = m[row] * (data['x'][t, up[row]] - data['x'][t, down[row]])
    chosen, _, _, near, found = screen(len(m), row, ids, gap, shift)
    eligible = (m > 0.) & (obs['count'] > 0.) & (obs['n'] == 0.)
    a, b = np.sort(ids, axis=1).T
    order = np.lexsort((b, a, np.abs(gap), row))
    nearest = order[np.unique(row[order], return_index=True)[1]]
    nearest = nearest[eligible[row[nearest]] & (np.abs(shift[nearest]) > np.abs(gap[nearest]))]
    check(len(nearest) == (eligible & near).sum(), 'Nearest counts')
    picked = chosen[eligible & found]
    return [canonical(row[ix], ids[ix]) for ix in (nearest, picked)]


def stats(f, db, rows):
    events = np.unique(rows, axis=0)
    q = events[:, 0]
    families = db['family'][events[:, 1:]]
    keys = canonical(q, families)
    linked = f['links'][f['group'][q]]
    counts = np.unique(linked, return_counts=True)[1]
    return dict(repeated=len(rows), distinct=len(events), families=len(np.unique(keys, axis=0)),
                queries=len(np.unique(q)), linked=len(counts), top=int(counts.max()))


def main():
    lock = receipt('acquisition-lock')
    check(digest(OUT / 'acquisition-lock.json') == LOCK, 'Configuration drift')
    check(digest(Path(__file__).with_name('l120_acquire.py')) == lock['code'], 'Acquisition drift')
    path = OUT / 'unique.json'
    check(not path.exists(), 'Already counted')
    f, db, data = inputs()
    pairs, summaries = [], []
    for seeds, parent in zip(SEEDS, receipt('acquisition')['batches'], strict=True):
        rows = []
        for seed in seeds:
            bucket, owner = partition(db, seed)
            for i in range(len(BLOCKS)):
                rows.append(inventory(db, data, pools(db, bucket, owner, seed, i)))
            print('Counted', seed)
        values = [np.vstack(chunk) for chunk in zip(*rows)]
        pairs.append(values)
        for k, x in zip(('near', 'found'), values):
            check(len(x) == parent['totals'][k], 'Exposure count mismatch')
        summaries.append([stats(f, db, x) for x in values])
    union = [stats(f, db, np.vstack(x)) for x in zip(*pairs)]
    bind(path, dict(code=digest(Path(__file__)), source=digest(OUT / 'acquisition.json'),
                    order=['nearest', 'screen'], batches=summaries, union=union))


if __name__ == '__main__':
    main()
