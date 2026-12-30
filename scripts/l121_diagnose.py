"""Count repeated evidence, true support and reversals that can matter."""

from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l114_score import read
from l117_steps import BLOCKS, partition, pools
from l118_gap import ordinary
from l118_score import responses
from l119_audit import pivot
from l120_score import general
from l120_unique import canonical
from l121_depth import DEPTHS, reveal
from l121_run import SEEDS, inputs
from l121_score import verify

FIELDS = ('slots', 'reverse_wins', 'forward_wins', 'rescues', 'harms',
          'ordinary_queries', 'pivotal_queries')


def validate_samples(db, data, d, third):
    row, col = np.nonzero(d['rows'] >= 0)
    ix = d['rows'][row, col]
    check(np.isin(ix, third).all(), 'Outside T')
    check(np.array_equal(row, data['row'][ix]), 'Query drift')
    ids = db['pairs'][ix, 1:]
    families = db['family'][ids]
    keys = np.column_stack([np.repeat(row, 2), families.ravel()])
    check(len(np.unique(keys, axis=0)) == len(keys), 'Non-independent family')
    delta = d['mass'][row] * (data['x'][ix, d['up'][row]] - data['x'][ix, d['down'][row]])
    signs = reveal(np.arange(len(ix)), data['gap'][ix], delta)
    check(np.array_equal(signs, d['y'][row, col]), 'Preference mismatch')
    return row, col, canonical(row, ids)


def slices(d):
    depth, y = d['depth'], d['y']
    out = {}
    for i, k in enumerate(DEPTHS):
        enough = depth >= k
        out[f'all{k}'] = enough
        out[f'budget{k}'] = d['picks'][0, i]
        out[f'flat{k}'] = d['picks'][1, i]
        for n in range(k + 1):
            out[f'n{k}_{n}'] = enough & ((y[:, :k] > 0).sum(1) == n)
    first = y[:, 0] > 0
    agreement = y[:, 0] == y[:, 1]
    out['first_only'] = (depth >= 2) & first & ~agreement
    out['second_only'] = (depth >= 2) & ~first & ~agreement
    out['agree'] = (depth >= 2) & agreement
    out['unanimous'] = (depth == 4) & (np.abs(y.sum(1)) == 4)
    return out


def inventory(keys, f):
    a = np.vstack(keys)
    distinct = np.unique(a, axis=0)
    q = distinct[:, 0]
    cluster = f['links'][f['group'][q]]
    counts = np.unique(cluster, return_counts=True)[1]
    return dict(labels=len(a), distinct=len(distinct), queries=len(np.unique(q)),
                groups=len(np.unique(f['group'][q])), linked=len(counts),
                top=int(counts.max()) if len(counts) else 0)


def audit(f, db, data, mask, j, parent):
    pair_db = dict(family=db['family'], edges=np.column_stack([db['pairs'][:, 0], db['pairs']]))
    tables, receipts, users = {}, {}, {}
    for rep, seed in enumerate(SEEDS[j]):
        bucket, owner = partition(db, seed)
        pair_owner = partition(pair_db, seed)[1]
        for k in range(len(BLOCKS)):
            i = (j * len(SEEDS[j]) + rep) * len(BLOCKS) + k
            d = read(OUT / f'depth-{i}.npz')
            check(np.array_equal(d['ix'], np.flatnonzero(owner == k)), 'Wrong B')
            _, _, third = pools(db, bucket, owner, seed, k)
            row, col, keys = validate_samples(db, data, d, third)
            members = slices(d)
            for label in ('all', 'budget', 'flat'):
                for size in DEPTHS:
                    name = f'{label}{size}'
                    take = members[name][row] & (col < size)
                    receipts.setdefault(name, []).append(keys[take])
            ix = np.flatnonzero(mask & (pair_owner == k))
            n, a = general(data, ix, d)
            qr, hits, _ = responses(f, dict(d, alt_up=d['up'], alt_down=d['down']))
            _, save, harm, _ = pivot(qr, hits, d['active'])
            live = save + harm > 0
            measures = np.column_stack([np.ones(len(n)), n - a, a, save, harm, n > 0, live])
            for name, choose in members.items():
                tables[name] = tables.get(name, 0) + measures[choose].sum(0)
                users.setdefault(name, []).append(np.flatnonzero(choose & live))
        print('Checked', seed)
    support = {k: inventory(v, f) for k, v in receipts.items()}
    for name, info in support.items():
        size = int(name[-1])
        check(info['labels'] == tables[name][0] * size, 'Label count')
        if not name.startswith('all'):
            check(info['labels'] == parent['exposure']['slots'], 'Budget drift')
    for size in DEPTHS:
        changed = sum(tables[f'n{size}_{i}'] for i in range(size // 2 + 1, size + 1))
        check(np.array_equal(changed[:3], parent['exposure'][f'all{size}_ordinary']),
              'Ordinary replay drift')
    for name, parts in users.items():
        ids = np.unique(np.concatenate(parts))
        group = np.unique(f['group'][ids])
        tables[name] = np.r_[tables[name], len(ids), len(group), len(np.unique(f['links'][group]))]
    return dict(payments=support, outcomes={k: v.astype(int).tolist() for k, v in tables.items()})


def main():
    path = OUT / 'diagnostic.json'
    check(not path.exists(), 'Existing audit')
    verify()
    parent = receipt('report')
    check(parent['selection'] == digest(OUT / 'selection.json'), 'Selection drift')
    check(parent['code'] == digest(Path(__file__).with_name('l121_score.py')), 'Score drift')
    f, db, data = inputs()
    f.update(cap=data['cap'], grid=data['grid'])
    mask = ordinary(db)
    rows = [audit(f, db, data, mask, i, b) for i, b in enumerate(parent['batches'])]
    bind(path, dict(code=digest(Path(__file__)), source=digest(OUT / 'report.json'),
                    fields=[*FIELDS, 'distinct_pivotal', 'groups_pivotal', 'linked_pivotal'],
                    batches=rows))


if __name__ == '__main__':
    main()
