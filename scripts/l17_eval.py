"""Frozen single replay; bootstrap query averages, not pairs or seeds."""

from contextlib import chdir

import numpy as np
import torch

from l1_encode import bind, check, digest
from l13_eval import compare
from l13_scores import D, SEEDS, SIZE, order, unchanged
from l14_rank import view
from l15_scale import verify_trace
from l15_slates import DATA, OUT, panel, receipt
from l16_eval import quality
from l16_pool import external
from l16_review import flow
from l17_train import AUDIT, PAIRS, SHIFT, STATES, config, predict
from l17_utility import I, J, center, network


def prior(name, ds):
    with chdir(PAIRS):
        check(digest(OUT / 'audit.json') == AUDIT, 'Reference drift')
        path = DATA / (name + '-predictions.npz')
        check(digest(path) == receipt('audit')['panels'][name]['sha'], 'Residual drift')
        with np.load(path) as z:
            for k in ('ids', 'start', 'gains', 'ideal', 'total', 'judged'):
                check(np.array_equal(z[k], ds[k]), k)
            return {k: z['residual_' + k] for k in ('XA', 'D')}


def corrections(ds, arm, seed, lock):
    key = f'{arm}-{seed}'
    base = key.replace('GO-X-', 'GO-')
    path = STATES / (base + '.pt')
    check(digest(path) == lock['states'][base], base)
    x = view(ds, 'XA').astype('f')
    model = network(x.shape[-1])
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    effect = predict(model.eval(), x)
    if arm == 'GO-X':
        effect -= lock['slopes'][base] * center(ds['start'].astype('d'))
    return effect * lock['factors'][key]


def attribute(ds, ranks, gain):
    """Two-path adjacent-swap accounting and exact cumulative DCG decomposition."""
    mask = np.zeros((SIZE, SIZE), dtype=bool)
    valid = ds['ideal'] > 0
    y, seen, ideal = [ds[k][valid] for k in ('gains', 'judged', 'ideal')]
    levels = np.unique(y[y > 0])
    increments = np.diff(np.r_[0., levels])
    part, grades, flips = [], [], []
    for ranking in ranks:
        r = ranking[valid]
        parts = [flow(t, g, m, mask, z) for t, g, m, z in zip(r, y, seen, ideal, strict=True)]
        part.append(np.mean(parts, 0)[1:])
        inv = np.argsort(r, axis=1)
        moved = (inv[:, I] > inv[:, J]) & (inv[:, J] < 10)
        flips.append(float(moved.sum(1).mean()))
        shift = D[inv] - D
        grades.append([v * (((y >= level) * shift).sum(1) / ideal).mean()
                       for level, v in zip(levels, increments, strict=True)])
    pairs = np.mean(part, 0)
    bands = np.mean(grades, 0)
    check(abs(pairs.sum() - gain) < 1.e-7 and abs(bands.sum() - gain) < 1.e-7, 'Accounting')
    return dict(known=pairs[0].tolist(), unknown=pairs[1].tolist(),
                levels=levels.tolist(), bands=bands.tolist(), flips=float(np.mean(flips)))


def evaluate(name, lock):
    with chdir(PAIRS if name == 'trec' else SHIFT):
        ds = external() if name == 'trec' else panel(name)
    valid = ds['ideal'] > 0
    base = quality(ds, unchanged(ds))
    rows, results = {}, {}
    signals = prior(name, ds)
    for arm in (*lock['arms'], 'GO-X'):
        signals[arm] = np.stack([corrections(ds, arm, s, lock) for s in SEEDS])
    raw = {k: ds[k] for k in ('ids', 'start', 'gains', 'ideal', 'total', 'judged')}
    if 'year' in ds:
        raw['year'] = ds['year']
    for arm, residual in signals.items():
        check(np.isfinite(residual).all(), 'Nonfinite')
        ranks = [order(ds['start'] + v, ds['ids']) for v in residual]
        scores = np.stack([quality(ds, r) for r in ranks])
        avg = scores.mean(0)
        delta = compare(ds, avg, base)
        flow_parts = attribute(ds, ranks, delta['gain'])
        row = dict(quality=avg[valid].mean(0).tolist(), delta=delta, flow=flow_parts,
                   seeds=(scores[:, valid, 0] - base[valid, 0]).mean(1).tolist())
        if 'year' in ds:
            row['years'] = {str(y): float((avg - base)[ds['year'] == y, 0].mean())
                            for y in (19, 20)}
        results[arm], rows[arm] = avg, row
        raw['residual_' + arm] = residual
        print(name, arm, round(delta['gain'], 6))
    pairs = [('GO', k) for k in results if k != 'GO']
    pairs += [('GS', 'S'), ('O', 'S'), ('ALL', 'GO')]
    if 'SEL' in results:
        pairs.extend(('SEL', k) for k in ('GO', 'ALL', 'RND', 'KEEP') if k in results)
    contrasts = {a + ':' + b: compare(ds, results[a], results[b]) for a, b in pairs}
    path = DATA / (name + '-predictions.npz')
    np.savez_compressed(path, **raw)
    return dict(n=int(valid.sum()), sha=digest(path), base=base[valid].mean(0).tolist(),
                rows=rows, contrasts=contrasts)


def decide(panels):
    main = panels['eval']
    row = main['rows']['GO']
    delta = row['delta']
    return dict(ranking=delta['gain'] >= .003 and delta['ci'][0] > 0. and min(row['seeds']) > 0.,
                controls=all(main['contrasts']['GO:' + k]['gain'] > 0. for k in ('XA', 'D', 'S')),
                recall=delta['r10_delta'] >= -.005,
                wands=panels['wands']['rows']['GO']['delta']['gain'] >= 0.,
                trec=panels['trec']['rows']['GO']['delta']['gain'] >= 0.)


if __name__ == '__main__':
    check(not (OUT / 'audit.json').exists(), 'Already evaluated')
    torch.set_num_threads(1)
    lock = receipt('lock')
    check(config() == lock['config'], 'Lock mismatch')
    trace = verify_trace(lock)
    panels = {k: evaluate(k, lock) for k in ('eval', 'wands', 'trec')}
    checks = decide(panels)
    bind(OUT / 'audit.json', dict(panels=panels, checks=checks, promote=all(checks.values()),
                                 trace=trace, lock=digest(OUT / 'lock.json')))
    print(checks)
