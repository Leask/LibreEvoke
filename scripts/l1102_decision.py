"""Separate selection value and calibration on a fixed set of decisions."""

import numpy as np
from scipy.stats import rankdata

from l1_encode import check
from l123_bias import balance


def measure(outgoing, scores, value):
    check(len(outgoing) == len(value) and scores.shape == (len(value), 2), 'Layout')
    check(np.isfinite(scores).all() and np.isfinite(value).all(), 'Finite decisions')
    choices = scores.argmax(axis=0)
    rows = []
    for k, index in enumerate(choices):
        keep = outgoing == outgoing[index]
        keep[index] = False
        other = value[keep].mean() if keep.any() else value[index]
        rows.append([scores[index, k], value[index], value[index] - value.mean(),
                     value[index] - other, value[index] - value[choices[1 - k]],
                     float(not keep.any())])
    return np.array(rows)


def pooled_rank(pred, target, strata):
    _, group = np.unique(strata, axis=0, return_inverse=True)
    total = 0.
    count = 0
    for i in np.unique(group):
        mask = group == i
        ranks = rankdata(np.column_stack((pred[mask], target[mask])), axis=0)
        centered = ranks - ranks.mean(axis=0)
        length = np.linalg.norm(centered, axis=0)
        if length.min() == 0.:
            continue
        n = len(centered)
        total += n * (centered[:, 0] @ centered[:, 1]) / length.prod()
        count += n
    return dict(n=count, rho=float(total / count) if count else None)


def report(rows):
    meta, records = zip(*rows, strict=True)
    group, fold, size = np.array(meta).T
    out = dict(n=len(rows), groups=len(np.unique(group)))
    weights = balance(group)
    for k, name in enumerate(('learned', 'permuted')):
        data = np.asarray(records)[:, k, :]
        pred, actual = data[:, :2].T
        scope = np.column_stack((fold, np.floor(np.log2(size)).astype(int)))
        signs = [int(mask.sum()) for mask in (actual > 0., actual < 0., actual == 0.)]
        out[name] = dict(active=int((pred > 0.).sum()), signs=signs,
                         single=int(data[:, 5].sum()),
                         query=data[:, 1:5].mean(0).tolist(),
                         component=(weights @ data[:, 1:5]).tolist(),
                         raw=pooled_rank(pred, actual, scope[:, :1]),
                         matched=pooled_rank(pred, actual, scope))
    return out


def decide(tables):
    main, rest = tables['all'], tables['outside']
    keys = [(main, 'query'), (main, 'component'), (rest, 'query')]
    choice = all(min(t['learned'][k][1:]) > 0. for t, k in keys)
    fire = True
    for t in (main, rest):
        raw, matched, control = (t[arm][k]['rho'] for arm, k in
                                 [('learned', 'raw'), ('learned', 'matched'), ('permuted', 'matched')])
        fire &= None not in (raw, matched, control) and raw > 0. and matched > max(0., control)
    return dict(choice=choice, fire=fire)
