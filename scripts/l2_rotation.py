"""Transfer within-grade teacher direction; measure actual strict swaps."""

import numpy as np
import torch

from l2_metrics import delta, evaluate

ARMS = ('True', 'Shuffle', 'Reverse')


def centered(x, y):
    # Use an observed item as origin to keep constant groups exactly zero.
    out = x.clone()
    for level in y.unique():
        ix = y == level
        z = x[ix]
        a = z - z[0]
        out[ix] = a - a.mean()
    return out


def unit(x, y):
    a = centered(x, y)
    norm = torch.linalg.vector_norm(a)
    silent = norm == 0
    safe = torch.where(silent, torch.ones_like(norm), norm)
    return torch.where(silent, torch.zeros_like(a), a / safe), silent


def objective(z, target, y):
    q, silent = unit(z, y)
    return -(q @ target), silent


def within(x, y):
    return x - np.array([x[y == k].mean() for k in y])


def evaluate_one(z, ref, t, y):
    a = within(z.astype(float), y)
    b = within(t, y)
    power = np.linalg.norm(a) * np.linalg.norm(b)
    ix, jx = np.where((y[:, None] == y) & (t[:, None] > t))
    corr = (a @ b / power) if power else 0.
    if not len(ix):
        return [.5, corr, 0., 0., 0.]
    now = .5 * (1 + np.sign(z[ix] - z[jx]))
    prev = .5 * (1 + np.sign(ref[ix] - ref[jx]))
    return [now.mean(dtype=float), corr, np.maximum(now - prev, 0.).mean(dtype=float),
            np.maximum(prev - now, 0.).mean(dtype=float), len(ix)]


def assess(pred, targets, y, sizes):
    cuts = sizes.cumsum()[:-1]
    zero = np.split(pred['zero'], cuts)
    labels = np.split(y, cuts)
    values, stats = {}, {}
    for name, z in pred.items():
        panel = np.array([evaluate_one(*items) for items in
                          zip(np.split(z, cuts), zero, targets, labels, strict=True)])
        ndcg, strict = evaluate(z, y, sizes).mean(0).tolist()
        values[name] = panel[:, 0]
        acc, cos, fixed, broken = panel[:, :4].mean(0).tolist()
        stats[name] = dict(accuracy=acc, cosine=cos, fixed=fixed, broken=broken,
                           pairs=int(panel[:, 4].sum()), empty=int((panel[:, 4] == 0).sum()),
                           ndcg=ndcg, strict=strict)
    for v in stats.values():
        if abs(v['accuracy'] - stats['zero']['accuracy'] - v['fixed'] + v['broken']) > 1.e-10:
            raise ValueError('Bad net change')
    gaps = {name: delta(values['True'], v) for name, v in values.items() if name != 'True'}
    checks = dict(primary=min(gaps[k]['mean'] for k in ('zero', 'Shuffle', 'FreeGrade')) >= .005,
                  lower=min(gaps[k]['ci'][0] for k in ('Shuffle', 'FreeGrade')) > 0.,
                  sign=gaps['Reverse']['mean'] > 0.,
                  direction=stats['True']['cosine'] > stats['Shuffle']['cosine'],
                  human=all(stats['True'][k] >= stats['zero'][k] - .002 for k in ('ndcg', 'strict')))
    return dict(stats=stats, checks=checks, gaps=gaps, advance=all(checks.values()))
