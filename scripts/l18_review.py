"""Post-decision checks: strict relevance, bounded usage and score attribution."""

from contextlib import chdir
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l13_eval import compare
from l13_scores import D, order, unchanged
from l14_data import grades, inputs
from l15_slates import DATA, LEGACY, OLD, OUT, receipt
from l16_eval import quality
from l16_grades import differences, strict
from l17_review import split
from l18_eval import predictions
from l18_features import PANELS
from l18_ridge import GAP, standard
from l18_train import STATES, config, load


def prefix(ids, teacher, n):
    """Only the initial prefix changes. Does not require tail scores."""
    rank = np.broadcast_to(np.arange(ids.shape[1]), ids.shape).copy()
    rank[:, :n] = order(teacher[:, :n], ids[:, :n])
    return rank


def strict_target(name, ds):
    if name == 'eval':
        with chdir(OLD):
            total = [int((v >= 1.).sum()) for v in grades(inputs(), 'eval')]
        threshold = 1.
    elif name == 'trec':
        total, threshold = ds['total'], 2.
    else:
        with chdir(LEGACY), np.load(DATA / 'wands.npz') as z:
            check(np.array_equal(z['total'], ds['total']), 'Exact label alignment')
            total, threshold = z['exact'], 3.
    return threshold, np.array([D[:min(k, 10)].sum() for k in total])


def decompose(ds, truth, p, original):
    """Attribute the small Q correction without rescaling either component."""
    b, ids = ds['start'].astype('d'), ds['ids']

    def effect(delta):
        rank = order(b + delta * (GAP / np.sqrt(2.)), ids)
        return quality(ds, rank)[:, 0] - original[:, 0]
    full = effect(truth)
    copied = effect(p)
    rest = effect(truth - p)
    learned = .5 * (copied + full - rest)
    valid = ds['ideal'] > 0
    return dict(learned=differences(ds, learned, valid),
                residual=differences(ds, full - learned, valid),
                copied_alone=differences(ds, copied, valid),
                residual_alone=differences(ds, rest, valid))


def review(name, lock, record):
    ds, data, t = load(name)
    path = DATA / f'{name}-scores.npz'
    check(digest(path) == record['sha'], name)
    ids = ds['ids']
    valid = ds['ideal'] > 0
    base = quality(ds, unchanged(ds))
    limit, ideal = strict_target(name, ds)
    details = {}
    components = {}
    with np.load(path) as z:
        check(np.array_equal(z['ids'], ids) and np.array_equal(z['start'], ds['start']), 'IDs')
        for arm, scores in predictions(data, z['start'], t, lock, name == 'eval'):
            check(np.array_equal(z[arm], scores), 'Prediction drift: ' + arm)
            gain = quality(ds, order(scores, ids))[:, 0] - base[:, 0]
            check(abs(gain[valid].mean() - record['rows'][arm]['delta']['gain']) < 1.e-9,
                  'Evaluation drift')
        for k in (5, 10, 20):
            rank = prefix(ids, t, k)
            step = compare(ds, quality(ds, rank), base)
            if k <= 10:
                check(abs(step['r10_delta']) < 1.e-12, 'Prefix changed recall')
            details[str(k)] = dict(delta=step, effects=split(ds, rank)[valid].mean(0).tolist(),
                                   strict=differences(ds, strict(ds, rank, limit, ideal), ideal > 0))
        for k in ('Q-small', 'L-H', 'LQ-H', 'L-HT', 'C-H', 'CQ-H'):
            if k in z:
                rank = order(z[k], ids)
                details[k] = dict(strict=differences(ds, strict(ds, rank, limit, ideal), ideal > 0))
        for k in ('X-T', 'L-T', 'C-T'):
            if k in z:
                with np.load(STATES / (k + '.npz')) as model:
                    p = (z[k] - z['start']) / model['factor']
                components[k] = decompose(ds, standard(t), p, base)
    return dict(n_strict=int((ideal > 0).sum()), threshold=limit, prefix=details,
                components=components, replayed=len(record['rows']))


if __name__ == '__main__':
    lock, audit = receipt('lock'), receipt('audit')
    check(config() == lock['config'] and digest(OUT / 'lock.json') == audit['lock'], 'Binding')
    files = {k: review(k, lock, audit['panels'][k]) for k in PANELS[1:]}
    bind(OUT / 'review.json', dict(files=files, code=digest(Path(__file__)),
                                   audit=digest(OUT / 'audit.json')))
    print('Reproduced', sum(v['replayed'] for v in files.values()))
