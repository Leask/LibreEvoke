"""Evaluate sealed L1.16 A decisions, never reselect against B."""

from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l114_score import aggregate, read
from l116_moves import ARMS, verify
from l116_run import BLOCKS, SEEDS, config


def verified():
    rec = receipt('selection')
    check(config() == receipt('lock') and rec['lock'] == digest(OUT / 'lock.json'), 'Selection drift')
    for name, sha in rec['files'].items():
        check(digest(OUT / name) == sha, name)
    return read(OUT / 'fixed.npz')


def outcomes(f, d):
    ix, q, delta = d['ix'], f['q'], d['delta'].astype('d')
    used = verify(q, delta, f['m'], f['limit'], d['active'])
    take = (2 * ix[:, None] + [0, 1]).ravel()
    row = f['row'][take]
    x = f['x'][take] / q[row]
    lex = f['alpha'] * f['lex'][ix].ravel()
    gap = np.einsum('ij,ij->i', q[row], x) + lex
    ref = (f['sem'][ix] + f['alpha'] * f['lex'][ix]).ravel()
    check(np.array_equal(gap > 0., ref > 0.) and np.allclose(gap, ref, atol=2.e-6), 'Frozen drift')
    frozen = (gap > 0.).reshape(-1, 2)
    out = dict(group=f['g'][ix], ix=ix, frozen=frozen.all(1))
    both = dict(frozen=frozen)
    for k, name in enumerate(ARMS):
        w = (q + delta[:, k]).astype('f2').astype('d')
        s = np.einsum('ij,ij->i', w[row], x) + lex
        check(np.array_equal(s[used[row, k] == 0.], gap[used[row, k] == 0.]), 'No-op drift')
        win = (s > 0.).reshape(-1, 2)
        both[name] = win
        out[name] = win.all(1)
        out[name + '_rescued'] = out[name] & ~out['frozen']
        out[name + '_damaged'] = ~out[name] & out['frozen']
    # Summarize actual changes on the evaluated sides, not unused training rows.
    energy = np.square(delta).sum(2)
    exposure = np.bincount(row, minlength=len(q))
    stats = dict(count=np.full(len(ARMS), len(row)), actions=exposure @ (used > 0.),
                 mass=exposure @ used, energy=exposure @ energy,
                 peak=exposure @ abs(delta).max(2),
                 a_saved=d['stats'][:, :, 0].sum(0), a_lost=d['stats'][:, :, 1].sum(0))
    return out, both, stats


def decision(stats):
    c = stats['comparisons']
    return dict(
        size=all(c['four:' + k]['mean'] >= .0025 for k in ('one', 'frozen')),
        controls=all(c['four:' + k]['ci'][0] > 0. for k in ('one', 'frozen', 'add', 'perm')),
        repeat=sum(r['four'] > r['one'] for r in stats['repeats']) >= 6,
        pooled=all(stats['pooled']['four'] >= stats['pooled'][k] for k in ('one', 'frozen')))


def summarize(rows, links):
    controls = [('four', k) for k in ('one', 'two', 'add', 'random', 'perm', 'wide4')]
    contrasts = [('two', 'one'), ('wide2', 'wide1'), ('wide4', 'wide1'), ('cap4', 'cap1'),
                 ('cap2', 'cap1'), ('clean4', 'clean1'), ('backed4', 'backed1'), ('clean4', 'four')]
    stats = aggregate(rows, [(k, 'frozen') for k in ARMS] + controls + contrasts, links)
    stats['pooled'] = {k: int(rows[k].sum()) for k in stats['means']}
    return stats


def main():
    check(not (OUT / 'report.json').exists(), 'Existing scores')
    f = verified()
    regions, singles, exposure = [], [], []
    for rep in range(len(SEEDS)):
        for k in range(len(BLOCKS)):
            ix = rep * len(BLOCKS) + k
            rows, side, counts = outcomes(f, read(OUT / f'actions-{ix}.npz'))
            # L1.14's aggregate() groups every three split codes into a repetition.
            rows['split'] = np.full(len(rows['ix']), rep * 3)
            regions.append(rows)
            singles.append(side)
            exposure.append(counts)
        covered = np.concatenate([v['ix'] for v in regions[-len(BLOCKS):]])
        check(np.array_equal(np.sort(covered), np.arange(14987)), 'Incomplete panel')
    joint = {k: np.concatenate([v[k] for v in regions]) for k in regions[0]}
    sides = {k: np.concatenate([v[k] for v in singles]) for k in singles[0]}
    sums = {k: np.sum([v[k] for v in exposure], axis=0) for k in exposure[0]}
    stats = summarize(joint, f['links'])
    checks = decision(stats)
    info = {}
    for i, k in enumerate(ARMS):
        info[k] = {name: float(v[i]) for name, v in sums.items()}
        info[k]['side_net'] = int(sides[k].sum() - sides['frozen'].sum())
    files = {}
    for name, values in [('joint', joint), ('sides', sides)]:
        path = OUT / (name + '.npz')
        check(not path.exists(), name)
        np.savez_compressed(path, **values)
        files[path.name] = digest(path)
    bind(OUT / 'report.json', dict(selection=digest(OUT / 'selection.json'), files=files,
                                   code=digest(Path(__file__)), exposure=info, stats=stats,
                                   checks=checks, advance=all(checks.values())))
    print(checks)


if __name__ == '__main__':
    main()
