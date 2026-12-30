"""L2.25a: compare off-list titles to the best occupied human grade."""

import numpy as np
import torch
from torch.nn.functional import softplus

from l2_metrics import delta, evaluate

ARMS = ('Center', 'Global', 'Shuffle', 'Link')


def anchors(grades, sizes):
    if sum(sizes) != len(grades) or (sizes <= 0).any() or not np.isin(grades, range(4)).all():
        raise ValueError('Invalid slates')
    return [g == g.max() for g in np.split(grades, sizes.cumsum()[:-1])]


def margins(own, extra, masks):
    if sum(map(len, masks)) != len(own) or extra.shape != (len(masks), 16):
        raise ValueError('Invalid layout')
    slices = np.split(own.astype(float), np.cumsum(list(map(len, masks)))[:-1])
    return extra.astype(float).mean(1) - np.array([x[m].mean() for x, m in zip(slices, masks, strict=True)])


def targets(zero, teacher):
    if zero.shape != teacher.shape or zero.ndim != 1 or len(zero) < 2:
        raise ValueError('Unaligned bridge')
    order = np.random.default_rng(22502).permutation(len(zero))
    perm = np.empty_like(order)
    perm[order] = np.roll(order, 1)
    r = teacher - zero
    if not np.isfinite(r).all() or np.std(r) <= .001 or np.array_equal(r[perm], r):
        raise ValueError('No variation')
    return dict(Link=teacher, Global=zero + r.mean(), Shuffle=zero + r[perm]), perm


def objective(own, extra, grades, target, link):
    i, j = torch.where(grades[:, None] > grades)
    if not len(i) or own.shape != grades.shape or extra.shape != target.shape or extra.shape != (16,):
        raise ValueError('Training contrast')
    human = softplus(own[j] - own[i]).mean()
    difference = extra - target
    within = (difference - difference.mean()).square().mean()
    if link is None:
        return human + .5 * within
    z = extra.mean() - own[grades == grades.max()].mean()
    return human + .5 * (within + (z - link).square())


def assess(data, grade, sizes, goal):
    if set(data) != {'zero', *ARMS}:
        raise ValueError('Missing arm')
    masks = anchors(grade, sizes)
    stats, errors = {}, {}
    for name, (z, off) in data.items():
        gap = margins(z, off, masks)
        diff = gap - goal
        ndcg, strict = evaluate(z, grade, sizes).mean(0)
        errors[name] = (diff - diff.mean()) ** 2
        stats[name] = dict(ndcg=float(ndcg), strict=float(strict), bias=float(diff.mean()),
                           mse=float((diff ** 2).mean()), centered=float(errors[name].mean()))
    effects = {k: delta(errors['Link'], x) for k, x in errors.items() if k != 'Link'}
    head, base = stats['Link'], stats['zero']
    checks = dict(reduction=head['centered'] <= .95 * base['centered'],
                  control=max(effects[k]['mean'] for k in ARMS if k != 'Link') < 0.,
                  lower=effects['Shuffle']['ci'][1] < 0.,
                  retain=min(head[k] - base[k] for k in ('ndcg', 'strict')) >= -.002)
    return dict(stats=stats, effects=effects, checks=checks, advance=all(checks.values()))
