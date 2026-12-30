"""Is the supervised substitute identity valuable beyond rival count?"""

import numpy as np

from l2_metrics import delta

ARMS = ('All', 'Near', 'Random')


def sample(labels, rng):
    hi = np.flatnonzero(labels == 3)
    low = np.flatnonzero(labels == 2)
    full = np.where(labels[:, None] > labels)
    if not full[0].size:
        raise ValueError('Non-strict input')
    if not hi.size or not low.size:
        return {k: full for k in ARMS}, False
    other = np.sort(rng.choice(np.flatnonzero(labels != 3), len(low), replace=False))

    def pairs(items):
        return np.repeat(hi, len(items)), np.tile(items, len(hi))

    return dict(All=full, Near=pairs(low), Random=pairs(other)), not np.array_equal(low, other)


def layout(rows, grades):
    schedule = {k: [] for k in ARMS}
    rng = np.random.default_rng(21301)
    changed = count = near = full = 0
    for _, a, b in rows:
        y = grades[a:b]
        arms, different = sample(y, rng)
        changed += different
        if (y == 3).any() and (y == 2).any():
            count += 1
            near += len(arms['Near'][0])
        full += len(arms['All'][0])
        if len(arms['Near'][0]) != len(arms['Random'][0]):
            raise ValueError('Count mismatch')
        for k, (hi, lo) in arms.items():
            if not (y[hi] > y[lo]).all():
                raise ValueError('Wrong supervision')
            schedule[k].append((hi, lo))
    if (len(rows), count, near, full) != (199, 159, 9020, 19861) or changed < 64:
        raise ValueError('Insufficient matched support')
    return schedule, dict(changed=changed, count=count, near=near, full=full)


def substitutions(z, start, labels, lengths):
    measures = []
    for high, n in zip(lengths.cumsum(), lengths, strict=True):
        sl = slice(high - n, high)
        y = labels[sl]
        i, j = np.nonzero((y[:, None] == 3) & (y[None, :] == 2))
        if i.size:
            now, old = [np.sign(v[sl][i] - v[sl][j]).astype(float) for v in (z, start)]
            change = .5 * (now - old)
            measures.append([.5 + .5 * now.mean(), np.maximum(change, 0).mean(),
                             np.maximum(-change, 0).mean()])
    if not measures:
        raise ValueError('No exact against substitute')
    data = np.array(measures)
    return data[:, 0], dict(n=len(measures), **dict(zip(
        ('accuracy', 'fixed', 'broken'), data.mean(0).tolist(), strict=True)))


def decide(gaps, work, es):
    diffs = {k: delta(es['Near'], es[k]) for k in es if k != 'Near'}
    checks = dict(
        primary=min(gaps[k]['ndcg']['mean'] for k in ('zero', 'C', 'All', 'Random')) >= .001,
        lower=gaps['Random']['ndcg']['ci'][0] > 0.,
        substitutes=min(diffs[k]['mean'] for k in ('Random', 'All')) > 0.,
        keep=min(gaps[k][m]['mean'] for k in ('zero', 'C') for m in ('coverage', 'strict')) >= -.002,
        cost=work['Near']['count'] == work['zero']['count']
        and all(work['Near'][m] <= work['zero'][m] for m in ('mean', 'p95')))
    return dict(checks=checks, es_gaps=diffs, advance=all(checks.values()))
