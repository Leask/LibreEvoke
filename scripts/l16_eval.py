"""One locked L1.6 replay. Query means after separate seed rankings."""

from contextlib import chdir

import numpy as np
import torch

from l1_encode import bind, check, digest
from l13_eval import bootstrap, compare
from l13_scores import SEEDS, metrics, order, unchanged
from l15_scale import residual
from l15_slates import DATA, OUT, panel, receipt
from l16_pairs import ARMS, I, J, design, inputs, network, support
from l16_pool import external
from l16_train import PREV, STATES, config, predict


def quality(ds, ranking):
    values = metrics(ds, ranking)
    if 'year' in ds:
        y = np.take_along_axis(ds['gains'], ranking, axis=1)
        values[:, 1] = (y[:, :10] >= 2).sum(1) / np.maximum(1, ds['total'])
    return values


def corrections(ds, arm, seed, idx, lock):
    if arm in ('XA', 'XA-P'):
        with chdir(PREV):
            r = residual(ds, arm, seed, receipt('lock')['states'])
            mass = receipt('scale')['rms'][arm][idx]
        r = r * (lock['config']['rms'][idx] / mass)
        return r[:, I] - r[:, J], r
    key = f'{arm}-{seed}'
    path = STATES / (key + '.pt')
    check(digest(path) == lock['states'][key], key)
    model = network(inputs(ds, arm).shape[-1])
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    edges, r = predict(model.eval(), ds, arm)
    return edges, r * lock['factors'][key]


def accuracy(d, gap):
    return (d['matches'] * (.5 + .5 * d['sign'] * np.sign(gap))).sum(1)


def crossings(d, ranks):
    inv = np.argsort(ranks, axis=1)
    swaps = inv[:, I] > inv[:, J]
    good = d['known'] & (d['sign'] < 0)
    bad = d['known'] & (d['sign'] > 0)
    return [int((swaps & good).sum()), int((swaps & bad).sum())]


def summarize(ds, values):
    valid = ds['ideal'] > 0
    return dict(mean=float(values[valid].mean()), ci=bootstrap(ds, values))


def evaluate(name, lock):
    if name == 'trec':
        ds = external()
    else:
        with chdir(PREV):
            ds = panel(name)
    d = design(ds)
    check(d['eligible'].any(), 'No matched support')
    matched = dict(ds, ideal=d['eligible'].astype('f'))
    base = quality(ds, unchanged(ds))
    valid = ds['ideal'] > 0
    rows = {}
    signals = {}
    results = {}
    raw = {k: ds[k] for k in ('ids', 'start', 'gains', 'judged', 'ideal', 'total')}
    if 'year' in ds:
        raw['year'] = ds['year']
    for arm in ('XA', 'XA-P', *ARMS):
        if arm == 'W' and name == 'wands':
            continue
        proposals = [corrections(ds, arm, seed, i, lock) for i, seed in enumerate(SEEDS)]
        edges = np.stack([v for v, _ in proposals])
        r = np.stack([v for _, v in proposals])
        check(np.isfinite(edges).all() and np.isfinite(r).all(), 'Nonfinite residuals')
        ranks = [order(ds['start'] + v, ds['ids']) for v in r]
        values = np.stack([quality(ds, rank) for rank in ranks])
        avg = values.mean(0)
        projected = np.mean([accuracy(d, v[:, I] - v[:, J]) for v in r], axis=0)
        direct = np.mean([accuracy(d, v) for v in edges], axis=0)
        row = dict(quality=avg[valid].mean(0).tolist(), delta=compare(ds, avg, base),
                   direct=summarize(matched, direct), projected=summarize(matched, projected),
                   crossings=np.mean([crossings(d, rank) for rank in ranks], axis=0).tolist(),
                   seeds=(values[:, valid, 0] - base[valid, 0]).mean(1).tolist())
        if 'year' in ds:
            row['years'] = {str(y): float((avg - base)[ds['year'] == y, 0].mean())
                            for y in (19, 20)}
        rows[arm], signals[arm], results[arm] = row, projected, avg
        raw['residual_' + arm] = r
        raw['edge_' + arm] = edges
    pairs = [('P', arm) for arm in rows if arm != 'P']
    contrasts = {arm: dict(sign=summarize(matched, signals[p] - signals[arm]),
                            quality=compare(ds, results[p], results[arm]))
                 for p, arm in pairs}
    path = DATA / (name + '-predictions.npz')
    np.savez_compressed(path, **raw)
    print(name, support(d), base[valid].mean(0), flush=True)
    for k, v in rows.items():
        print(k, round(v['projected']['mean'], 5), round(v['delta']['gain'], 6))
    return dict(support=support(d), n=int(valid.sum()), sha=digest(path),
                base=base[valid].mean(0).tolist(), rows=rows, contrasts=contrasts,
                opportunities=[int((d['known'] & (d['sign'] == k)).sum()) for k in (-1, 1)])


def decide(panels):
    main, ext = panels['eval'], panels['trec']
    row = main['rows']['P']
    ref = main['contrasts']['XA']
    delta = row['delta']
    return dict(direction=ref['sign']['mean'] >= .02 and ref['sign']['ci'][0] > 0.,
                controls=all(main['contrasts'][k]['sign']['mean'] > 0. for k in ('B', 'N', 'U')),
                ranking=delta['gain'] >= .003 and delta['ci'][0] > 0. and min(row['seeds']) > 0.,
                vs_xa=ref['quality']['gain'] > 0., recall=delta['r10_delta'] >= -.005,
                wands=panels['wands']['rows']['P']['delta']['gain'] >= 0.,
                support=ext['support']['n'] >= 30,
                external=ext['rows']['P']['delta']['gain'] >= 0. and
                ext['rows']['P']['projected']['mean'] > .5)


if __name__ == '__main__':
    check(not (OUT / 'audit.json').exists(), 'Already evaluated')
    torch.set_num_threads(1)
    lock = receipt('lock')
    check(config() == lock['config'], 'Lock mismatch')
    panels = {k: evaluate(k, lock) for k in ('eval', 'wands', 'trec')}
    checks = decide(panels)
    bind(OUT / 'audit.json', dict(panels=panels, checks=checks, promote=all(checks.values()),
                                 lock=digest(OUT / 'lock.json')))
    print(checks)
