"""Independent hard-outcome validity of a silent-pool margin signal."""

from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l111_eval import interval
from l114_score import read
from l117_steps import BLOCKS, partition, pools
from l118_gap import ordinary
from l118_score import dual, responses
from l119_audit import pivot
from l120_margin import NAMES, evidence
from l120_run import SEEDS, inputs
from l120_score import general, policies, verify

FIELDS = ('folds', 'ordinary_reverse', 'ordinary_forward', 'pivot_reverse',
          'pivot_forward', 'joint_saved', 'joint_lost')


def subsets(d, target, extra):
    """T corroboration is exploratory extra information, not a new fitted arm."""
    quiet = d['quiet']
    value, mass = d['right'].T
    positive = quiet & (value > 0.)
    negative = quiet & (value < 0.)
    silent = target[:, 1] == 0.
    confirm = silent & (extra[:, 0] > 0.)
    opposes = silent & (extra[:, 0] < 0.)
    return dict(quiet=quiet, absent=quiet & (mass == 0.),
                cancel=quiet & (mass > 0.) & (value == 0.),
                forward=negative, reverse=positive,
                agree_reverse=positive & confirm, disagree=positive & opposes,
                agree_forward=negative & opposes,
                hard_reverse=positive & (target[:, 0] > 0.),
                hard_forward=positive & (target[:, 0] < 0.),
                selected=d['actions'][NAMES.index('bridge')],
                added=d['actions'][NAMES.index('bridge')] & ~d['actions'][NAMES.index('hard')],
                removed=d['actions'][NAMES.index('hard')] & ~d['actions'][NAMES.index('bridge')])


def unit(row, hits, active, mask):
    step = active.astype(int) + mask
    return dual(hits[np.arange(len(row)), step[row]])


def measure(f, data, d, ix, t):
    original = policies(d, f['block'])['original']
    move = d['up'], d['down'], d['mass']
    hard, soft, _ = evidence(data, t, move)
    n, a = general(data, ix, d)
    row, hits, _ = responses(f, dict(d, alt_up=move[0], alt_down=move[1]))
    win, save, harm, _ = pivot(row, hits, d['active'])
    base = dual(win)
    check(np.array_equal(base, dual(hits[np.arange(len(row)), original[row]])), 'A1 drift')
    groups = f['group']
    counts = np.column_stack([np.ones(len(groups)), n - a, a, save, harm])
    out = {}
    for name, mask in subsets(d, hard, soft).items():
        check(not (mask & ~d['quiet']).any(), 'Non-silent comparison')
        result = unit(row, hits, d['active'], mask)
        cols = [np.bincount(groups[mask], weights=w[mask], minlength=int(groups.max()) + 1)
                for w in counts.T]
        cols.extend(np.bincount(f['g'][d['ix']], weights=w, minlength=len(cols[0]))
                    for w in (result > base, result < base))
        out[name] = np.column_stack(cols)
    return out


def contrast(groups, links, i):
    rev, fwd = groups[:, i:i + 2].T
    live = (rev + fwd) > 0
    if not live.any():
        return None
    value = (rev[live] - fwd[live]) / (rev[live] + fwd[live])
    _, inv = np.unique(links[np.flatnonzero(live)], return_inverse=True)
    means = np.bincount(inv, weights=value) / np.bincount(inv)
    return dict(components=len(value), linked=len(means), mean=interval(value),
                by_link=interval(means), pooled=float(rev.sum() / (rev.sum() + fwd.sum())))


def audit(f, db, data, j, parent):
    pair_db = dict(family=db['family'], edges=np.column_stack([db['pairs'][:, 0], db['pairs']]))
    mask = ordinary(db)
    total = {}
    for rep, seed in enumerate(SEEDS[j]):
        bucket, owner = partition(db, seed)
        take = partition(pair_db, seed)[1]
        for k in range(len(BLOCKS)):
            i = (j * len(SEEDS[j]) + rep) * len(BLOCKS) + k
            d = read(OUT / f'margin-{i}.npz')
            check(np.array_equal(np.flatnonzero(owner == k), d['ix']), 'Wrong ownership')
            _, support, target = pools(db, bucket, owner, seed, k)
            move = d['up'], d['down'], d['mass']
            check(np.array_equal(d['right'], evidence(data, support, move)[1]), 'A2 drift')
            ix = np.flatnonzero(mask & (take == k))
            for key, g in measure(f, data, d, ix, target).items():
                total[key] = total.get(key, 0) + g
        print('Checked', seed)
    stats = {}
    for key, g in total.items():
        stats[key] = dict(counts=g.sum(0).astype(int).tolist(),
                          ordinary=contrast(g, f['links'], 1),
                          pivotal=contrast(g, f['links'], 3))
    chosen = stats['selected']['counts']
    check(chosen[:3] == parent['exposure']['bridge_ordinary'], 'Ordinary drift')
    check(chosen[-2:] == parent['dual']['counts']['bridge'], 'Dual drift')
    for j in range(5):
        check(sum(stats[k]['counts'][j] for k in ('absent', 'cancel', 'forward', 'reverse'))
              == stats['quiet']['counts'][j], 'Silent partition drift')
    return stats


def main():
    path = OUT / 'transfer.json'
    check(not path.exists(), 'Existing audit')
    verify()
    parent = receipt('report')
    check(parent['selection'] == digest(OUT / 'selection.json'), 'Selection drift')
    check(parent['code'] == digest(Path(__file__).with_name('l120_score.py')), 'Score drift')
    f, db, data = inputs()
    f.update(cap=data['cap'], grid=data['grid'])
    out = [audit(f, db, data, i, r) for i, r in enumerate(parent['batches'])]
    bind(path, dict(source=digest(OUT / 'report.json'), code=digest(Path(__file__)),
                    fields=list(FIELDS), batches=out))


if __name__ == '__main__':
    main()
