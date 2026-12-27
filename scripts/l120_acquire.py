"""Simulate label acquisition on T, then measure strict transfer on B."""

from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT
from l111_eval import interval
from l117_steps import BLOCKS, partition, pools, proposal
from l118_gap import ordinary
from l118_score import dual, responses
from l118_sign import observe
from l119_score import rates
from l120_margin import evidence
from l120_run import inputs
from l120_score import general, verify

PARENT = '4fd6cb3b985c31d4f7a40abb4e06250ddf337864bdc83e4f10197dd7c7fe2ca5'
SEEDS = [list(range(start, start + 8)) for start in (12040, 12060)]
ARM = ('screen', 'agree')


def fraction(score, legal):
    """One fifth of available slots in expectation, sharing the last tie."""
    out = np.zeros(len(score))
    n = legal.sum()
    if not n:
        return out
    budget = n / 5.
    cut = np.partition(score[legal], n - int(np.ceil(budget)))[n - int(np.ceil(budget))]
    high = legal & (score > cut)
    tied = legal & (score == cut)
    out[high] = 1.
    out[tied] = (budget - high.sum()) / tied.sum()
    return out


def screen(n, row, endpoints, gap, delta):
    """Pure pre-label screen: no preference order or signed gap is needed."""
    a, b = np.sort(endpoints, axis=1).T
    slack = np.abs(delta) - np.abs(gap)

    def choose(cost):
        ix = np.full(n, len(row), int)
        order = np.lexsort((b, a, cost, row))
        first = np.unique(row[order], return_index=True)[1]
        ix[row[order[first]]] = order[first]
        return ix

    choice = choose(-slack)
    success = np.r_[slack > 0., False]
    size = np.bincount(row, minlength=n)
    avg = np.bincount(row, weights=slack > 0., minlength=n) / np.maximum(1, size)
    return choice, size, avg, success[choose(np.abs(gap))], success[choice]


def reveal(chosen, gap, delta, take):
    """Only consult the signed preference of the selected crossing."""
    out = np.zeros(len(take), int)
    i = chosen[take]
    forward = gap[i] + delta[i] > 0.
    reverse = gap[i] - delta[i] > 0.
    check((forward != reverse).all(), 'Selected an uninformative pair')
    out[take] = reverse.astype(int) - forward
    return out


def shortlist(legal, soft, slope, mass, count, size):
    bins = np.column_stack([legal, mass, np.floor(np.log2(np.maximum(1, count))),
                            np.floor(np.log2(np.maximum(1, size)))])
    codes = np.unique(bins, axis=0, return_inverse=True)[1].ravel()
    select = fraction(soft / np.maximum(1, count), legal)
    gradient = fraction(slope / np.maximum(1, count), legal)
    matched = rates(codes, select)
    check(np.isclose(matched.sum(), legal.sum() / 5.), 'Matched budget')
    return dict(margin=select, matched=matched, gradient=gradient)


def acquire(db, data, split):
    first, second, t = split
    move = proposal(data, first)
    up, down, m = move
    obs = observe(data, second, move)
    active = (m > 0.) & (obs['count'] > 0)
    _, soft, slope = evidence(data, second, move)
    row = data['row'][t]
    gap = data['gap'][t]
    delta = m[row] * (data['x'][t, up[row]] - data['x'][t, down[row]])
    chosen, size, avg, near, found = screen(
        len(m), row, db['pairs'][t, 1:], gap, delta)
    legal = active & (obs['n'] == 0) & (size > 0)
    slots = shortlist(legal, soft[:, 1], slope[:, 1], m, obs['count'], size)
    take = legal & found
    sign = reveal(chosen, gap, delta, take)
    actions = dict(screen=sign > 0, agree=(sign > 0) & (soft[:, 0] > 0.))
    outcomes = dict(legal=legal, uniform=avg * legal, near=near & legal, found=take)
    for k, v in slots.items():
        outcomes[k + '_slots'] = v
        outcomes[k + '_uniform'] = v * avg
        outcomes[k + '_found'] = v * found
    return dict(active=active, up=up, down=down, mass=m), actions, outcomes


def replay(f, data, ix, d, actions):
    row, hits, _ = responses(f, dict(d, alt_up=d['up'], alt_down=d['down']))
    n, a = general(data, ix, d)
    active = d['active'].astype(int)
    base = dual(hits[np.arange(len(row)), active[row]])
    out = {}
    for k, flip in actions.items():
        step = active + flip
        win = dual(hits[np.arange(len(row)), step[row]])
        out[k] = np.array([flip.sum(), (n - a)[flip].sum(), a[flip].sum(),
                           (win > base).sum(), (win < base).sum()])
    return out


def paired(x, total, links):
    g = np.flatnonzero(total > 0)
    component = x[g] / total[g]
    inv = np.unique(links[g], return_inverse=True)[1]
    linked = np.bincount(inv, weights=component) / np.bincount(inv)
    return dict(component=interval(component), linked=interval(linked))


def batch(f, db, data, mask, seeds):
    pair_db = dict(family=db['family'], edges=np.column_stack([db['pairs'][:, 0], db['pairs']]))
    total, tests, spread = {}, {k: np.zeros(5, int) for k in ARM}, []
    for seed in seeds:
        bucket, owner = partition(db, seed)
        take = partition(pair_db, seed)[1]
        one = {}
        for k, pair in enumerate(BLOCKS):
            d, actions, outcomes = acquire(db, data, pools(db, bucket, owner, seed, k))
            for key, x in outcomes.items():
                g = np.bincount(f['group'], weights=x)
                total[key] = total.get(key, 0) + g
                one[key] = one.get(key, 0.) + g.sum()
            ix = np.flatnonzero(mask & (take == k))
            check(np.isin(bucket[db['pairs'][ix, 1:]], pair).all(), 'Ordinary overlap')
            d['ix'] = np.flatnonzero(owner == k)
            for key, value in replay(f, data, ix, d, actions).items():
                tests[key] += value.astype(int)
        spread.append([float((one['margin_' + k] - one['matched_' + k]) / one['margin_slots'])
                       for k in ('uniform', 'found')])
        print('Screened', seed)
    summary = {key: float(v.sum()) for key, v in total.items()}
    contrasts = {}
    for key in ('uniform', 'found'):
        for control in ('matched', 'gradient'):
            diff = total['margin_' + key] - total[control + '_' + key]
            contrasts[key + ':' + control] = paired(diff, total['legal'], f['links'])
    contrasts['screen:near'] = paired(total['found'] - total['near'], total['legal'], f['links'])
    return dict(totals=summary, contrasts=contrasts, seeds=spread,
                transfer={k: v.tolist() for k, v in tests.items()})


def main():
    verify()
    path = OUT / 'acquisition.json'
    check(not path.exists() and digest(OUT / 'transfer.json') == PARENT, 'Parent drift')
    design = Path(__file__).with_name('l1-20-acquisition.md')
    bind(OUT / 'acquisition-lock.json', dict(code=digest(Path(__file__)), seeds=SEEDS,
                                              design=digest(design), parent=PARENT))
    f, db, data = inputs()
    f.update(cap=data['cap'], grid=data['grid'])
    mask = ordinary(db)
    results = [batch(f, db, data, mask, seeds) for seeds in SEEDS]
    bind(path, dict(lock=digest(OUT / 'acquisition-lock.json'), batches=results))


if __name__ == '__main__':
    main()
