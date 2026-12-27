"""B-only replay of sealed L1.15 moves, including abstentions and harms."""

from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l114_score import aggregate, read
from l115_moves import FIELDS, GATES, gates, weights
from l115_run import BLOCKS, SEEDS, config

POLICIES = (*GATES, 'null', 'random')


def classify(rows):
    """Mutually exclusive states available on A, independent of B."""
    mask = gates(rows)
    return dict(unavailable=~mask['forced'],
                nonpositive=mask['forced'] & ~mask['positive'],
                destructive=mask['positive'] & ~mask['clean'],
                fragile=mask['clean'] & ~mask['backed'],
                backed=mask['backed'])


def outcomes(f, d, kind):
    q, idx = f['q'], d['ix']
    take = (2 * idx[:, None] + [0, 1]).ravel()
    row = f['row'][take]
    diff = f['x'][take] / q[row]
    lexical = f['alpha'] * f['lex'][idx].ravel()
    rows = dict(zip(FIELDS, d[kind].T, strict=True))
    direct = kind == 'direct'
    anchor = q if direct else (q * (1. + d['anchor'])).astype('f2').astype('d')

    def margins(w):
        return np.einsum('ij,ij->i', diff, w[row]) + lexical

    base = margins(q)
    ref = (f['sem'][idx] + f['alpha'] * f['lex'][idx]).ravel()
    check(np.array_equal(base > 0., ref > 0.), 'Frozen decision drift')
    check(np.allclose(base, ref, atol=2.e-6), 'Frozen score drift')
    old = (margins(anchor) > 0.).reshape(-1, 2)
    untouched = weights(anchor, rows, np.zeros(len(q), bool))
    check(np.array_equal(untouched, anchor), 'No-op changed weights')
    if direct:
        check(np.array_equal(margins(untouched), base), 'No-op changed score')
    result = dict(group=f['g'][idx], ix=idx, anchor=old.all(1),
                  frozen=(base > 0.).reshape(-1, 2).all(1))
    active = gates(rows)
    active.update(null=rows['pbacked'] > 0, random=active['backed'])
    side = dict(group=f['group'][row], q=f['ids'][row], old=old.ravel())
    for name, mask in classify(rows).items():
        side[name] = mask[row]
    for name, mask in active.items():
        prefix = {'null': 'p', 'random': 'r'}.get(name, '')
        w = weights(anchor, rows, mask, prefix)
        if direct:
            check(np.array_equal(q.sum(1), w.sum(1)), 'Mass changed')
        check(np.array_equal(mask, (w != anchor).any(1)), 'Action mismatch')
        good = (margins(w) > 0.).reshape(-1, 2)
        side['side_' + name] = good.ravel()
        result[name] = good.all(1)
        result[name + '_any'] = mask[row].reshape(-1, 2).any(1)
        result[name + '_both'] = mask[row].reshape(-1, 2).all(1)
        result[name + '_rescue'] = result[name] & ~result['anchor']
        result[name + '_damage'] = ~result[name] & result['anchor']
    return result, side


def summary(parts, links):
    scores = {k: np.concatenate([a[k] for a, _ in parts]) for k in parts[0][0]}
    sides = {k: np.concatenate([b[k] for _, b in parts]) for k in parts[0][1]}
    for i in range(len(SEEDS)):
        idx = scores['ix'][scores['split'] == 3 * i]
        check(np.array_equal(np.sort(idx), np.arange(14987)), 'Panel coverage')
    comp = [(k, 'anchor') for k in POLICIES] + [('backed', k) for k in (*POLICIES, 'frozen') if k != 'backed']
    comp.extend([('positive', 'forced'), ('clean', 'positive'), ('anchor', 'frozen')])
    stats = aggregate(scores, comp, links)
    stats['pooled'] = {k: int(scores[k].sum()) for k in stats['means']}
    strata = {}
    prior = sides['old']
    new = sides['side_forced']
    for k in ('unavailable', 'nonpositive', 'destructive', 'fragile', 'backed'):
        select = sides[k]
        strata[k] = dict(n=int(select.sum()), distinct_queries=len(np.unique(sides['q'][select])),
                         rescued=int((select & new & ~prior).sum()),
                         damaged=int((select & ~new & prior).sum()))
    stats['strata'] = strata
    stats['side_net'] = {k: int(sides['side_' + k].sum() - prior.sum()) for k in POLICIES}
    return scores, sides, stats


def decide(stats):
    cm = stats['comparisons']
    return dict(gain=cm['backed:anchor']['mean'] >= .0025,
                robust=all(cm['backed:' + k]['ci'][0] > 0. for k in ('anchor', 'null', 'random')),
                repeated=sum(s['backed'] > s['anchor'] for s in stats['repeats']) >= 3,
                pooled=stats['pooled']['backed'] >= stats['pooled']['anchor'])


def verified():
    run = receipt('selection')
    check(config() == receipt('lock') and run['lock'] == digest(OUT / 'lock.json'), 'Selection drift')
    for filename, sha in run['files'].items():
        check(digest(OUT / filename) == sha, filename)
    return read(OUT / 'fixed.npz')


def main():
    check(not (OUT / 'report.json').exists(), 'Already scored')
    f = verified()
    stats, files = {}, {}
    for kind in ('direct', 'signed'):
        parts = []
        for i in range(len(SEEDS) * len(BLOCKS)):
            d = read(OUT / f'actions-{i}.npz')
            rows, side = outcomes(f, d, kind)
            # L1.14 aggregate groups split codes by integer division by three.
            rows['split'] = np.full(len(d['ix']), 3 * (i // len(BLOCKS)))
            parts.append((rows, side))
        scores, sides, stats[kind] = summary(parts, f['links'])
        for key, data in [('joint', scores), ('side', sides)]:
            path = OUT / f'{kind}-{key}.npz'
            check(not path.exists(), 'Existing outcome')
            np.savez_compressed(path, **data)
            files[path.name] = digest(path)
    checks = decide(stats['direct'])
    bind(OUT / 'report.json', dict(code=digest(Path(__file__)), selection=digest(OUT / 'selection.json'),
                                   stats=stats, files=files, checks=checks, advance=all(checks.values())))
    print(checks)


if __name__ == '__main__':
    main()
