"""Post-decision gain thresholds and a scale-controlled title/passage teacher."""

from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l13_eval import bootstrap
from l13_scores import D, order
from l15_slates import DATA, LEGACY, OUT, receipt
from l16_pool import read


def levels(ds, rank):
    y = ds['gains']
    new = np.take_along_axis(y, rank, 1)
    den = np.maximum(ds['ideal'], 1.e-10)
    parts = np.column_stack([((new >= k).astype('d') - (y >= k)) @ D / den for k in (1, 2, 3)])
    check(np.allclose(parts.sum(1), (new - y) @ D / den, rtol=0., atol=1.e-9), 'Gains')
    return parts


def strict(ds, rank, threshold, ideal):
    y = (ds['gains'] >= threshold).astype('d')
    numerator = (np.take_along_axis(y, rank, 1) - y) @ D
    return numerator / np.maximum(ideal, 1.e-10)


def differences(ds, values, valid):
    check(valid.any(), 'Empty slice')
    return dict(mean=float(values[valid].mean()), ci=bootstrap(dict(ds, ideal=valid), values))


def inspect(name, scale):
    path = DATA / (name + '-predictions.npz')
    check(digest(path) == receipt('audit')['panels'][name]['sha'], 'Student')
    with np.load(path, allow_pickle=False) as z:
        ds = dict(z)
    src = DATA / (name + '-teacher.npy')
    check(digest(src) == receipt('teacher')['files'][name]['sha'], 'Teacher')
    teacher = np.load(src).astype('d')
    valid = ds['ideal'] > 0
    ds.update(domains=np.repeat(name, len(valid)), keys=np.arange(len(valid)))
    if name == 'trec':
        threshold = 2
        total = np.array([sum(g >= threshold for g in row) for row in read('held-grades')])
        check(np.array_equal(total, ds['total']), 'Answer denominator')
    else:
        threshold = 3
        with chdir(LEGACY), np.load(DATA / 'wands.npz') as z:
            check(np.array_equal(z['total'], ds['total']), 'Alignment')
            total = z['exact']
    ideal = np.array([D[:min(k, 10)].sum() for k in total])
    centered = teacher - teacher.mean(1, keepdims=True)
    unit = centered / np.maximum(centered.std(1, keepdims=True), 1.e-8)
    b = ds['start']
    scores = {k: b + ds['residual_' + k] for k in ('P', 'D', 'XA')}
    scores['teacher'] = teacher[None]
    scores['small'] = np.stack([b + unit * v / np.sqrt(2.) for v in scale])
    out = {}
    for arm, runs in scores.items():
        ranks = [order(s, ds['ids']) for s in runs]
        parts = np.mean([levels(ds, r) for r in ranks], 0)
        binary = np.mean([strict(ds, r, threshold, ideal) for r in ranks], 0)
        out[arm] = dict(parts=[differences(ds, v, valid) for v in parts.T],
                        ndcg=differences(ds, parts.sum(1), valid),
                        binary=differences(ds, binary, ideal > 0))
        if arm != 'small':
            old = receipt('review')['panels'][name][arm]['gain']['gain']
            check(abs(out[arm]['ndcg']['mean'] - old) < 1.e-9, 'Replay')
    return dict(arms=out, threshold=threshold, valid=int((ideal > 0).sum()))


if __name__ == '__main__':
    scales = receipt('lock')['config']['rms']
    panels = {k: inspect(k, scales) for k in ('wands', 'trec')}
    bind(OUT / 'thresholds.json', dict(code=digest(Path(__file__)), panels=panels,
                                      review=digest(OUT / 'review.json')))
