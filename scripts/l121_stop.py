"""Cost of certifying the exact fixed four-vote decision in prefix order."""

from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l114_score import read
from l117_steps import BLOCKS, partition
from l118_gap import ordinary
from l120_score import general
from l120_unique import canonical
from l121_run import SEEDS, inputs
from l121_score import verify
from l121_supply import ARMS, lock


def certify(y):
    """Stop on three positive votes or two negative votes (tie keeps A1)."""
    check(y.ndim == 2 and y.shape[1] == 4 and (np.abs(y) == 1).all(), 'Need four strict votes')
    yes = (y > 0).cumsum(axis=1)
    no = np.arange(1, 5) - yes
    final = (yes >= 3) | (no >= 2)
    count = final.argmax(axis=1) + 1
    result = yes[np.arange(len(y)), count - 1] >= 3
    check(np.array_equal(result, y.sum(1) > 0), 'Decision drift')
    return count, result


def costs(db, data, mask, schedules, j):
    pair_db = dict(family=db['family'], edges=np.column_stack([db['pairs'][:, 0], db['pairs']]))
    tables = {}
    for name, (source, _) in schedules.items():
        tables[name] = dict(counts=np.zeros(5, int), full=[], kept=[], changes=np.zeros((2, 3), int))
    for rep, seed in enumerate(SEEDS[j]):
        owner = partition(pair_db, seed)[1]
        for k in range(len(BLOCKS)):
            i = (j * len(SEEDS[j]) + rep) * len(BLOCKS) + k
            ix = np.flatnonzero(mask & (owner == k))
            for name, (source, _) in schedules.items():
                path = OUT / f'{name}-{i}.npz'
                check(digest(path) == source[path.name], 'Supply changed')
                d = read(path)
                t = tables[name]
                q = np.flatnonzero(d['depth'] == 4)
                y = d['y'][q]
                count, decision = certify(y)
                t['counts'] += np.bincount(count, minlength=5)
                ids = db['pairs'][d['rows'][q].ravel(), 1:]
                keys = canonical(np.repeat(q, 4), ids)
                t['full'].append(keys)
                t['kept'].append(keys[(np.arange(4) < count[:, None]).ravel()])
                # Decompose 4 vs 2 on ordinary B, not a joint counterfactual.
                n, a = general(data, ix, d)
                first_two = y[:, :2].sum(1) > 0
                for side, take in enumerate((decision & ~first_two, first_two & ~decision)):
                    u = q[take]
                    plus = a[u].sum()
                    minus = n[u].sum() - plus
                    wins, losses = (minus, plus) if side == 0 else (plus, minus)
                    t['changes'][side] += np.array([len(u), wins, losses], int)
        print('Certified', seed)
    result = {}
    for name, t in tables.items():
        b = schedules[name][1][j]
        x, delta = b['exposure'], t['changes']
        v4, v2 = (np.array(x[key + '_ordinary']) for key in ('all4', 'second4'))
        check(v4[0] - v2[0] == delta[0, 0] - delta[1, 0], 'Action count drift')
        check((v4 - v2) @ [0, 1, -1] == delta.sum(0) @ [0, 1, -1], 'Net drift')
        full, kept = (np.vstack(t[key]) for key in ('full', 'kept'))
        distinct = [len(np.unique(keys, axis=0)) for keys in (full, kept)]
        check(len(full) == 4 * x['depth'][4] and len(kept) == t['counts'] @ np.arange(5), 'Cost drift')
        ref = b['payments']['all4' if name == 'depth' else '4']
        check(distinct[0] == ref['distinct'], 'Identity drift')
        result[name] = dict(counts=t['counts'][2:].tolist(), slots=[len(full), len(kept)],
                            distinct=distinct, add=delta[0].tolist(), veto=delta[1].tolist())
    return result


def main():
    path = OUT / 'stop.json'
    check(not path.exists(), 'Existing certificate')
    verify()
    supply, sel = receipt('supply'), receipt('supply-selection')
    check(lock() == receipt('supply-lock') and sel['lock'] == digest(OUT / 'supply-lock.json'), 'Lock')
    check(supply['source'] == digest(OUT / 'supply-selection.json'), 'Supply selection')
    check(receipt('diagnostic')['source'] == digest(OUT / 'report.json'), 'Main scores')
    original = [dict(exposure=b['exposure'], payments=a['payments'])
                for b, a in zip(receipt('report')['batches'], receipt('diagnostic')['batches'])]
    schedules = {'depth': (receipt('selection')['files'], original)}
    schedules.update({name: (sel['files'], supply['batches'][name]) for name in ARMS})
    _, db, data = inputs()
    mask = ordinary(db)
    batches = [costs(db, data, mask, schedules, j) for j in range(2)]
    bind(path, dict(source=digest(OUT / 'supply.json'), code=digest(Path(__file__)), batches=batches))


if __name__ == '__main__':
    main()
