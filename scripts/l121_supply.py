"""Exploratory supply expansion on the locked L1.21 product partitions."""

from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l114_score import read
from l117_steps import BLOCKS, partition, pools
from l118_gap import ordinary
from l118_score import responses
from l119_audit import pivot
from l119_score import by_group, combined
from l120_score import general
from l121_depth import budget, pick, policy, reveal
from l121_diagnose import inventory, slices, validate_samples
from l121_run import SEEDS, inputs
from l121_score import BASE, GATES, decision, replay, summary, verify

ARMS = ('open', 'wide')


def supply(bucket, products, seed, k):
    other = sorted(set(range(8)) - set(BLOCKS[k]))
    order = np.random.default_rng(seed * 100 + k).permutation(other)
    # Pool all four non-proposer buckets, not just their two internal sets.
    return np.flatnonzero(np.isin(bucket[products], order[2:]).all(axis=1))


def choose(f, db, data, prior, t, seed):
    d = {key: prior[key] for key in ('up', 'down', 'mass', 'active', 'ix')}
    row, gap = data['row'][t], data['gap'][t]
    shift = d['mass'][row] * (data['x'][t, d['up'][row]] - data['x'][t, d['down'][row]])
    ids = db['pairs'][t, 1:]
    selected, displaced = pick(d['active'], row, ids, db['family'], np.abs(shift) - np.abs(gap))
    valid = selected >= 0
    depth = valid.sum(1)
    picks, price = budget(depth, f['links'][f['group']], seed)
    rows = np.full_like(selected, -1)
    rows[valid] = t[selected[valid]]
    # The old scorer uses 'quiet' as the override eligibility mask.
    d.update(quiet=d['active'], depth=depth, displaced=displaced, rows=rows, y=reveal(selected, gap, shift),
             price=price, picks=picks)
    return d


def lock():
    return dict(code=digest(Path(__file__)), design=digest(Path(__file__).with_name('l1-21-supply.md')),
                parent=digest(OUT / 'diagnostic.json'))


def seal(f, db, data):
    files = {}
    for j, seed in enumerate(sum(SEEDS, [])):
        bucket, owner = partition(db, seed)
        for k in range(len(BLOCKS)):
            i = j * len(BLOCKS) + k
            prior = read(OUT / f'depth-{i}.npz')
            first, second, third = pools(db, bucket, owner, seed, k)
            wide = supply(bucket, db['pairs'][:, 1:], seed, k)
            check(np.isin(np.r_[second, third], wide).all(), 'Missing internal pair')
            check(not np.intersect1d(wide, first).size, 'A1 overlap')
            ids = db['pairs'][wide, 1:]
            forbidden = np.r_[db['pairs'][first, 1:].ravel(), db['edges'][owner == k, 2:].ravel()]
            check(not np.intersect1d(db['family'][ids], db['family'][forbidden]).size, 'Family overlap')
            lower = prior['depth']
            for arm, t in zip(ARMS, (third, wide)):
                d = choose(f, db, data, prior, t, 121000 + i)
                if arm == 'open':
                    m = prior['quiet']
                    check(np.array_equal(d['rows'][m], prior['rows'][m]), 'Non-nested open')
                check((d['depth'] >= lower).all(), 'Lost disjoint prefix capacity')
                lower = d['depth']
                validate_samples(db, data, d, t)
                policy(d)
                path = OUT / f'{arm}-{i}.npz'
                check(not path.exists(), 'Existing selection')
                np.savez_compressed(path, **d)
                files[path.name] = digest(path)
        print('Supply', seed)
    bind(OUT / 'supply-selection.json', dict(files=files, lock=digest(OUT / 'supply-lock.json')))


def audit(f, db, data, d, ix, tables, users, labels):
    row, hits, _ = responses(f, dict(d, alt_up=d['up'], alt_down=d['down']))
    _, save, harm, _ = pivot(row, hits, d['active'])
    live = save + harm > 0
    n, a = general(data, ix, d)
    measures = np.column_stack([np.ones(len(n)), n - a, a, save, harm, live])
    for name, take in slices(d).items():
        tables[name] = tables.get(name, 0) + measures[take].sum(0)
        users.setdefault(name, []).append(np.flatnonzero(take & live))
    row, col = np.nonzero(d['rows'] >= 0)
    ids = db['pairs'][d['rows'][row, col], 1:]
    keys = np.column_stack([row, np.sort(ids, axis=1)])
    for k in (1, 2, 4):
        labels.setdefault(str(k), []).append(keys[(col < k) & (d['depth'][row] >= k)])


def report(f, db, data, mask, j, arm, files):
    size = int(f['group'].max()) + 1
    pair_db = dict(family=db['family'], edges=np.column_stack([db['pairs'][:, 0], db['pairs']]))
    rows, counts, info, spread = [], [], [], []
    tables, users, labels = {}, {}, {}
    for rep, seed in enumerate(SEEDS[j]):
        bucket, owner = partition(db, seed)
        take = partition(pair_db, seed)[1]
        folds = []
        for k, pair in enumerate(BLOCKS):
            i = (j * len(SEEDS[j]) + rep) * len(BLOCKS) + k
            path = OUT / f'{arm}-{i}.npz'
            check(digest(path) == files[path.name], 'Supply drift')
            d = read(path)
            check(np.array_equal(d['ix'], np.flatnonzero(owner == k)), 'Wrong B')
            ix = np.flatnonzero(mask & (take == k))
            check(np.isin(bucket[db['pairs'][ix, 1:]], pair).all(), 'Outside B')
            scores, general_rows, exposure = replay(f, data, ix, d)
            folds.append(scores)
            counts.append(general_rows)
            info.append(exposure)
            audit(f, db, data, d, ix, tables, users, labels)
        one = combined([by_group(s, size) for s in folds])
        rows.append(one)
        use = one['total'] > 0
        spread.append({key: float((v[use] / one['total'][use]).mean())
                       for key, v in one.items() if key != 'total'})
        print('Replay', arm, seed)
    duals, gen = combined(rows), combined(counts)
    old = read(OUT / f'panel-{j}.npz')
    for name in ('total', BASE):
        check(np.array_equal(gen[name], old['gen_' + name]), 'Ordinary baseline')
        ref = by_group(dict(group=old['group'], original=old[BASE]), size)
        check(np.array_equal(duals[name], ref[name]), 'Dual baseline')
    joint, regular = (summary(item, f['links']) for item in (duals, gen))
    joint['seeds'] = spread
    checks = {k: decision(regular, joint, k) for k in GATES}
    for name, records in users.items():
        ids = np.unique(np.concatenate(records))
        clusters = np.unique(f['links'][f['group'][ids]])
        tables[name] = np.r_[tables[name], len(ids), len(clusters)].astype(int).tolist()
    return dict(dual=joint, ordinary=regular, checks=checks, outcomes=tables,
                net={k: float((v - duals[BASE]).sum()) for k, v in duals.items() if k != 'total'},
                payments={k: inventory(v, f) for k, v in labels.items()},
                exposure={k: v.tolist() for k, v in combined(info).items()})


def main():
    verify()
    parent = receipt('report')
    check(receipt('diagnostic')['source'] == digest(OUT / 'report.json'), 'Audit parent')
    check(receipt('diagnostic')['code'] == digest(Path(__file__).with_name('l121_diagnose.py')), 'Audit drift')
    check(parent['code'] == digest(Path(__file__).with_name('l121_score.py')), 'Score drift')
    for name, sha in parent['files'].items():
        check(digest(OUT / name) == sha, 'Panel drift')
    f, db, data = inputs()
    f.update(cap=data['cap'], grid=data['grid'])
    path = OUT / 'supply-lock.json'
    if not path.exists():
        bind(path, lock())
        seal(f, db, data)
    check(lock() == receipt('supply-lock'), 'Supply design drift')
    sel = receipt('supply-selection')
    check(sel['lock'] == digest(path) and len(sel['files']) == 896, 'Missing files')
    check(not (OUT / 'supply.json').exists(), 'Existing scores')
    mask = ordinary(db)
    batches = {arm: [report(f, db, data, mask, j, arm, sel['files']) for j in range(2)]
               for arm in ARMS}
    bind(OUT / 'supply.json', dict(batches=batches, source=digest(OUT / 'supply-selection.json')))


if __name__ == '__main__':
    main()
