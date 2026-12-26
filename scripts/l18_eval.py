"""Replay frozen evidence probes and audit shared XA/D mistakes."""

from contextlib import chdir

import numpy as np

from l1_encode import bind, check, digest
from l13_eval import bootstrap, compare
from l13_scores import D, order, unchanged
from l15_scale import verify_trace
from l15_slates import DATA, OUT, receipt
from l16_eval import quality
from l17_review import split
from l18_features import PANELS, PREV
from l18_ridge import GAP, arms, columns, score, standard
from l18_train import STATES, config, load

I, J = np.triu_indices(20, 1)
I, J = I[I < 10], J[I < 10]


def frozen(name, ds):
    with chdir(PREV):
        path = DATA / (name + '-predictions.npz')
        check(digest(path) == receipt('audit')['panels'][name]['sha'], 'Frozen predictions')
        with np.load(path) as z:
            for key in ('start', 'ids', 'ideal', 'gains', 'judged', 'total'):
                check(np.array_equal(z[key], ds[key]), key)
            return [z['residual_' + a].mean(0) for a in ('XA', 'D')]


def preference(r):
    rank = np.argsort(r, axis=1)
    return rank[:, I] < rank[:, J]


def consensus(ds, xa, d):
    y, known, b = ds['gains'], ds['judged'], ds['start']
    diff = y[:, I] - y[:, J]
    same = (xa == d) & ((b[:, I] - b[:, J]) < .5)
    both = same & known[:, I] & known[:, J] & (diff != 0)
    wrong = both & (xa != (diff > 0))
    right = both & ~wrong
    weight = abs(diff) * (D[I] - D[J]) / np.maximum(ds['ideal'][:, None], 1.e-10)
    counts = dict(wrong=int(wrong.sum()), right=int(right.sum()), all_close=int(same.sum()),
                  queries=int(wrong.any(1).sum()))
    return counts, (xa, wrong, right, weight)


def rescue(info, r):
    xa, wrong, right, weight = info
    flip = xa != preference(r)
    win, loss = flip & wrong, flip & right
    return dict(fixed=int(win.sum()), harmed=int(loss.sum()),
                opportunity=float(weight[win].sum()), damage=float(weight[loss].sum()))


def predictions(data, b, teacher, lock, catalog):
    yield 'Q', teacher
    yield 'Q-small', b + standard(teacher) * (GAP / np.sqrt(2.))
    for key, spec, _ in arms(catalog):
        path = STATES / f'{key}.npz'
        check(digest(path) == lock['states'][key], 'State drift')
        with np.load(path) as z:
            yield key, b + score(columns(data, spec), z)


def sections(data, valid, gain):
    short, numeric = data['slices'].T
    slices = dict(short=short, numeric=numeric, other=~(short | numeric))
    return {k: [int((s & valid).sum()), float(gain[s & valid].mean())]
            for k, s in slices.items() if (s & valid).any()}


def compare_arms(ds, values, parts, first, second):
    out = compare(ds, values[first], values[second])
    delta = parts[first] - parts[second]
    out.update(order=float(delta[ds['ideal'] > 0, 0].mean()), order_ci=bootstrap(ds, delta[:, 0]))
    return out


def replay(name, lock):
    ds, data, teacher = load(name)
    valid = ds['ideal'] > 0
    b = ds['start'].astype('d')
    base = quality(ds, unchanged(ds))
    counts, info = consensus(ds, *[preference(order(b + v, ds['ids'])) for v in frozen(name, ds)])
    raw = dict(ids=ds['ids'], start=b)
    values, parts, rows = {}, {}, {}
    for arm, scores in predictions(data, b, teacher, lock, name == 'eval'):
        check(np.isfinite(scores).all(), arm)
        raw[arm] = scores
        rank = order(scores, ds['ids'])
        vals = quality(ds, rank)
        gain = (vals - base)[:, 0]
        effects = split(ds, rank)
        check(np.allclose(gain, effects.sum(1), atol=1.e-9), 'Order and slots')
        row = dict(delta=compare(ds, vals, base), parts=effects[valid].mean(0).tolist(),
                   rescued=rescue(info, rank), slices=sections(data, valid, gain))
        if arm.endswith('-T'):
            # Fraction of standardized teacher pair-margin MSE saved vs zero.
            target = standard(teacher) * (GAP / np.sqrt(2.))
            row['copied'] = float(1. - ((scores - b - target) ** 2).sum() / (target ** 2).sum())
        if 'year' in ds:
            row['year'] = {str(y): float(gain[ds['year'] == y].mean()) for y in (19, 20)}
        rows[arm], values[arm], parts[arm] = row, vals, effects
        print(name, arm, round(row['delta']['gain'], 6), row['rescued']['fixed'],
              row['rescued']['harmed'])
    pairs = [('L-H', 'X-H'), ('Q', 'L-H'), ('Q-small', 'L-H')]
    for k in ('X', 'L', 'C'):
        if k + '-H' in rows:
            pairs.extend([(k + 'Q-H', k + '-H'), (k + '-HT', k + '-H'),
                          (k + '-HT', k + '-HB'), (k + '-T', k + '-H')])
    if name == 'eval':
        pairs.extend((arm, 'L-H') for arm in ('LA-H', 'LB-H', 'C-H'))
    contrasts = {a + ':' + c: compare_arms(ds, values, parts, a, c) for a, c in pairs}
    path = DATA / (name + '-scores.npz')
    np.savez_compressed(path, **raw)
    return dict(n=int(valid.sum()), sha=digest(path), base=base[valid].mean(0).tolist(),
                consensus=counts, rows=rows, contrasts=contrasts)


def decide(panels):
    contrasts = panels['eval']['contrasts']
    online = contrasts['LQ-H:L-H']
    kd = contrasts['L-HT:L-H']
    return dict(joint=online['ci'][0] > 0. and online['order'] > 0.,
                imitation=kd['ci'][0] > 0. and kd['order'] > 0. and
                contrasts['L-HT:L-HB']['ci'][0] > 0.,
                imitation_transfer=all(panels[k]['contrasts']['L-HT:L-H']['gain'] >= 0.
                                       for k in ('wands', 'trec')))


if __name__ == '__main__':
    check(not (OUT / 'audit.json').exists(), 'Replay complete')
    lock = receipt('lock')
    check(config() == lock['config'], 'Configuration drift')
    trace = verify_trace(lock)
    panels = {name: replay(name, lock) for name in PANELS[1:]}
    checks = decide(panels)
    bind(OUT / 'audit.json', dict(panels=panels, checks=checks, trace=trace,
                                 lock=digest(OUT / 'lock.json')))
    print(checks)
