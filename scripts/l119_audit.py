"""Post-hoc opportunity audit. Never fit or replace a sealed decision."""

from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l114_score import read
from l117_steps import BLOCKS, partition, pools
from l118_gap import ordinary
from l118_score import dual, responses
from l118_sign import observe
from l119_run import SEEDS, checked
from l119_score import MAIN, general, policies, verify

REPORT = '3c0202ad2a14c7df666a2c0675838df144f564a5c95f8019f87c6c4d2bc0dc57'
STATES = ('quiet', 'tied', 'aligned', 'challenge_keep', 'challenge_flip')
FIELDS = ('queries', 'general_save', 'general_harm', 'pivot_save', 'pivot_harm',
          'rescues_unobserved', 'rescues_general_loss', 'rescues_general_gain',
          'positive_pivots', 'negative_pivots', 'neutral_pivots',
          'positive_net', 'positive_net_without_ordinary_loss')


def signal(data, ix, move):
    """Signed continuous proximity to a boundary, without a larger move."""
    up, down, m = move
    r = data['row'][ix]
    shift = m[r] * (data['x'][ix, up[r]] - data['x'][ix, down[r]])
    length = np.hypot(shift, data['gap'][ix])
    vote = np.divide(-shift, length, out=np.zeros_like(shift), where=length > 0.)
    return np.bincount(r, weights=vote, minlength=len(up))


def classify(evidence, reverse):
    u, v = evidence['u'], evidence['v']
    check(not (reverse & (u >= v)).any(), 'Unsupported reversal')
    return np.select([evidence['n'] == 0, u == v, u > v, reverse],
                     [0, 1, 2, 4], default=3)


def pivot(row, hits, active):
    """Count one unilateral reversal only when its partner already wins."""
    win = np.where(active[row], hits[:, 1], hits[:, 0])
    other = win.reshape(-1, 2)[:, ::-1].ravel()
    swing = active[row] & (win != hits[:, 2])
    save = np.bincount(row[~win & swing & other], minlength=len(active))
    harm = np.bincount(row[win & swing & other], minlength=len(active))
    joint = (~win & swing).reshape(-1, 2).all(1)
    return win, save, harm, int(joint.sum())


def table(n, a, save, harm):
    change = n - 2. * a
    net = save - harm
    return np.column_stack([
        np.ones_like(a), n - a, a, save, harm, save * (n == 0),
        save * (change < 0), save * (change > 0),
        net > 0, net < 0, (net == 0) & (save > 0),
        np.maximum(0, net), np.maximum(0, net) * (change >= 0),
    ])


def diagnose(f, data, d, ix, support, target):
    move = d['up'], d['down'], d['mass']
    b = observe(data, support, move)
    t = observe(data, target, move)
    acts = policies(d)
    state = classify(b, acts[MAIN] == 2)
    check(np.array_equal(b['n'], d['observed']), 'Support changed')
    check(np.array_equal(state >= 3, d['challenge']), 'Challenge drift')
    active = d['active']
    n, a, gain, _ = general(data, ix, d, acts)
    row, hits, _ = responses(f, dict(d, alt_up=d['up'], alt_down=d['down']))
    win, save, harm, joint = pivot(row, hits, active)
    values = table(n, a, save, harm)
    masks = {key: active & (state == j) for j, key in enumerate(STATES)}
    soft = signal(data, support, move)
    masks.update(quiet_reverse=masks['quiet'] & (soft > 0.),
                 quiet_forward=masks['quiet'] & (soft < 0.),
                 quiet_zero=masks['quiet'] & (soft == 0.),
                 quiet_t_reverse=masks['quiet'] & (t['v'] > t['u']),
                 corroborated=d['challenge'] & (t['v'] > t['u']),
                 independent=d['local'])
    # B-only diagnostic: a query cannot pick a different sign per comparison.
    # Use unilateral net to nominate queries, then replay all actions jointly.
    full = dual(win)
    joint_results = {}
    for key, available in [('all', active), ('challenge', d['challenge'])]:
        for safe in (False, True):
            flip = available & (save > harm)
            if safe:
                flip &= gain >= 0.
            corrected = dual(np.where(flip[row], hits[:, 2], win))
            joint_results[key + ('_safe' if safe else '')] = np.array([
                flip.sum(), (corrected > full).sum(), (corrected < full).sum(),
                gain[flip].sum(), ((n == 0) & flip).sum(),
            ])
    return ({k: values[v].sum(0) for k, v in masks.items()}, joint_results, joint,
            f['group'][active & (save + harm > 0)], f['group'][d['challenge'] & (save + harm > 0)])


def summarize(f, db, data, mask, j, parent):
    pair_db = dict(family=db['family'], edges=np.column_stack([db['pairs'][:, 0], db['pairs']]))
    groups, narrow = [], []
    total, joint, both = {}, {}, 0
    for r, seed in enumerate(SEEDS[j]):
        bucket, owner = partition(db, seed)
        take = partition(pair_db, seed)[1]
        for k in range(len(BLOCKS)):
            i = (j * len(SEEDS[0]) + r) * len(BLOCKS) + k
            d = read(OUT / f'correction-{i}.npz')
            check(np.array_equal(d['ix'], np.flatnonzero(owner == k)), 'Ownership drift')
            _, support, target = pools(db, bucket, owner, seed, k)
            ix = np.flatnonzero(mask & (take == k))
            rows, coupled, count, g, sub = diagnose(f, data, d, ix, support, target)
            groups.append(g)
            narrow.append(sub)
            both += count
            for store, part in [(total, rows), (joint, coupled)]:
                for key, v in part.items():
                    store[key] = store.get(key, 0) + v
        print('Audited', seed)
    exp = parent['exposure']
    sums = sum(total[k] for k in STATES)
    check(sums[0] == exp['active'] and sums[1:3].sum() == exp['sensitive'], 'Coverage')
    check(sums[3] + both == exp['any_sign'], 'Opportunity mismatch')
    check(sum(total[k][3] for k in STATES[3:]) == exp['challenge_one'], 'Challenge mismatch')
    check(np.array_equal(total['challenge_flip'][:3], exp['residual_ordinary'][:3]), 'Action drift')

    def coverage(parts):
        g = np.concatenate(parts)
        return [len(np.unique(g)), len(np.unique(f['links'][g]))]

    return dict(strata={k: v.astype(int).tolist() for k, v in total.items()},
                simultaneous={k: v.astype(int).tolist() for k, v in joint.items()},
                needs_both=both, groups=coverage(groups), challenge_groups=coverage(narrow))


def main():
    verify()
    path = OUT / 'audit.json'
    check(not path.exists() and digest(OUT / 'report.json') == REPORT, 'Report drift')
    parent = receipt('report')
    f, db, data = checked()
    f.update(cap=data['cap'], grid=data['grid'])
    mask = ordinary(db)
    results = [summarize(f, db, data, mask, j, b) for j, b in enumerate(parent['batches'])]
    bind(path, dict(code=digest(Path(__file__)), report=REPORT,
                    fields=list(FIELDS), batches=results,
                    replay=['overrides', 'rescues', 'damage', 'general_net', 'no_general']))


if __name__ == '__main__':
    main()
