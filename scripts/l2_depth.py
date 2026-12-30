"""L2.35: relative log depth among unjudged background titles."""

import numpy as np
import torch
from torch.nn import functional as F

from l2_metrics import delta

ARMS = ('Grade', 'Sham', 'Depth')


def depth(grid, sizes):
    """1-based midrank against the external pool only, in log units."""
    if (grid.shape != (len(sizes), sizes.sum()) or not np.isfinite(grid).all()
            or (sizes <= 0).any() or len(sizes) < 2):
        raise ValueError('Expected aligned lists in a finite score matrix')
    out = []
    for row, n, end in zip(grid, sizes, sizes.cumsum(), strict=True):
        a = end - n
        bg = np.sort(np.r_[row[:a], row[end:]])
        key = row[a:end]
        lo = bg.searchsorted(key, side='left')
        hi = bg.searchsorted(key, side='right')
        out.append(np.log1p(bg.size - .5 * (lo + hi)))
    return np.concatenate(out)


def bandwidth(grid, sizes):
    out = []
    for row, n, end in zip(grid, sizes, sizes.cumsum(), strict=True):
        bg = np.r_[row[:end - n], row[end:]]
        if bg.size < 200:
            raise ValueError('Pool too small')
        z = np.partition(bg, [-200, -50])
        out.append(max(1.e-4, float(z[-50] - z[-200]) / 12.))
    return np.asarray(out)


def targets(student, teacher, labels, sizes):
    if (student.shape != teacher.shape or labels.shape != student.shape
            or labels.ndim != 1 or sizes.sum() != len(labels) or (sizes <= 0).any()
            or not np.isin(labels, np.arange(4)).all()):
        raise ValueError('Mismatched depth labels')
    change = teacher - student
    if not np.isfinite(change).all():
        raise ValueError('Nonfinite teacher correction')
    grade = np.empty_like(change, dtype=float)
    ids = np.arange(len(change))
    rng = np.random.default_rng(23501)
    for n, end in zip(sizes, sizes.cumsum(), strict=True):
        a = end - n
        y = labels[a:end]
        for k in np.unique(y):
            group = a + np.flatnonzero(y == k)
            grade[group] = change[group].mean()
            ids[group] = rng.permutation(group)
    return dict(Grade=grade, Sham=change[ids], Depth=change), ids


def smooth(scores, start, end, temperature):
    if not (scores.ndim == 1 and 0 <= start < end <= len(scores)
            and 0 < temperature < np.inf and end - start < len(scores)):
        raise ValueError('Invalid soft-rank problem')
    bg = torch.cat((scores[:start], scores[end:]))
    diff = bg[None, :] - scores[start:end, None]
    return torch.log1p(torch.sigmoid(diff / temperature).sum(1))


def losses(scores, start, end, labels, temperature, baseline, target):
    rank = smooth(scores, start, end, temperature)
    if rank.shape != labels.shape or baseline.shape != rank.shape or target.shape != rank.shape:
        raise ValueError('Shape drift')
    hi, lo = torch.where(labels[:, None] > labels)
    if not hi.numel():
        raise ValueError('No ordered comparisons')
    own = scores[start:end]
    human = F.softplus(own[lo] - own[hi]).mean()
    extra = F.smooth_l1_loss(rank - baseline.detach(), target.detach())
    return human, extra


def errors(value, teacher, sizes):
    if (value.shape != teacher.shape or value.ndim != 1 or sizes.sum() != len(value)
            or (sizes <= 0).any() or not np.isfinite(value - teacher).all()):
        raise ValueError('Bad depth error')
    raw = abs(value - teacher)
    return np.add.reduceat(raw, np.r_[0, sizes.cumsum()[:-1]]) / sizes


def decide(table, fit, work, empty):
    controls = ('Weight', 'Grade', 'Sham', 'Human')
    if set(table) != {*controls, 'zero', 'Depth', 'WeMM'} or set(fit) != set(table):
        raise ValueError('Missing contrast')
    effects = {}
    for arm, row in table.items():
        if arm == 'Depth':
            continue
        effects[arm] = {}
        for label, x, y in zip(('known', 'ndcg', 'strict', 'error'), table['Depth'], row, strict=True):
            valid = ~np.isnan(x)
            if x.shape != y.shape or not np.array_equal(valid, ~np.isnan(y)):
                raise ValueError('Denominator drift')
            effects[arm][label] = delta(x[valid], y[valid])
    w, d = work['Weight'], work['Depth']

    def gain(key, threshold):
        v = effects['Weight'][key]
        return v['mean'] >= threshold and v['ci'][0] > 0 and min(effects[k][key]['mean'] for k in controls) > 0

    checks = dict(
        learn=all(fit['Depth']['error'] < fit[k]['error'] and effects[k]['error']['mean'] < 0
                  for k in controls),
        coverage=gain('known', .002),
        order=gain('ndcg', .001) and effects['zero']['ndcg']['mean'] > 0,
        retain=min(effects[k][m]['mean'] for k in ('Weight', 'zero') for m in ('known', 'strict')) >= -.002,
        cost=d['count'] == w['count'] and not empty['Depth']
        and all(d[m] <= 1.02 * w[m] for m in ('mean', 'p95')))
    return dict(checks=checks, advance=all(checks.values()), effects=effects)
