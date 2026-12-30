"""Human reversal loss and episode-level decisions, L2.23a."""

import numpy as np
import torch
from torch.nn.functional import softplus

from l2_metrics import delta

ARMS = ('Weak', 'Side', 'Bind', 'Sham')
KEYS = ('zero', *ARMS)


def objective(m, arm):
    if arm not in ARMS or m.ndim != 2 or m.shape[1] != 2 or not len(m):
        raise ValueError('Bad contrast')
    if arm == 'Side':
        return softplus(-m).mean()
    if arm == 'Bind':
        return softplus(-m.mean(1)).mean()
    return softplus(-torch.amin(m, dim=1)).mean()


def orientation(row, labels):
    """Two common margins, then two private pairs per side."""
    if len(row) != 12 or row[0] == row[1] or len(set(row[2:])) != 10:
        raise ValueError('Identity')
    a, b, u, v, *d = row

    def sign(q, x, y):
        left, right = (('I', 'C', 'S', 'E').index(labels[q, k]) for k in (x, y))
        if left == right:
            raise ValueError('Tied edge')
        return 1 if left > right else -1

    m = [sign(q, u, v) for q in (a, b)]
    if sum(m) != 0:
        raise ValueError('Not reversed')
    for i in (0, 2, 4, 6):
        owner, other = (a, b) if i < 4 else (b, a)
        if any((other, item) in labels for item in d[i:i + 2]):
            raise ValueError('Private pair was shared')
        m.append(sign(owner, *d[i:i + 2]))
    return m


def contrasts(q, docs, private):
    width = 8 if private else 2
    if (q.ndim != 2 or len(q) % 2 or not len(q)
            or docs.shape != (len(q) // 2 * width, q.shape[1])):
        raise ValueError('Wrong shape')
    if private:
        return (q[:, None, :] * docs.reshape(len(q), 4, -1)).sum(-1).reshape(-1, 4, 2)
    return torch.bmm(q.reshape(-1, 2, q.shape[1]), docs.reshape(-1, 2, q.shape[1]).transpose(1, 2))


def outcomes(m):
    if not (m.ndim == 2 and m.shape[1] == 6 and len(m) and np.isfinite(m).all()):
        raise ValueError('Incomplete margins')
    x, y = m[:, :2].astype(float).T
    win = ((x > 0) & (y > 0)).astype(float)
    lose = ((x < 0) & (y < 0)).astype(float)
    a, bias = (x + y) / 2, np.abs(x - y) / 2
    credit = .5 + .5 * np.sign(m)
    return dict(win=win, loss=lose, net=win - lose, side=credit[:, :2].mean(1),
                direction=.5 + .5 * np.sign(a), binding=a, bias=bias,
                weak=np.minimum(x, y), private=credit[:, 2:].mean(1))


def evaluate(margins):
    if set(margins) != set(KEYS) or len({x.shape for x in margins.values()}) != 1:
        raise ValueError('Unpaired arms')
    table = {k: outcomes(v) for k, v in margins.items()}
    stats = {k: {metric: float(w.mean()) for metric, w in rec.items()}
             for k, rec in table.items()}
    effects = {k: {metric: delta(table['Weak'][metric], w) for metric, w in rec.items()}
               for k, rec in table.items() if k != 'Weak'}
    return dict(stats=stats, effects=effects)


def decide(data):
    jp, es = (data[k]['effects'] for k in ('jp', 'es'))
    base = es['zero']
    return dict(fit=jp['zero']['win']['mean'] > 0.,
                cross=base['win']['mean'] >= .01 and base['win']['ci'][0] > 0.,
                controls=all(es[k]['win']['mean'] > 0. for k in ('Side', 'Bind', 'Sham')),
                net=base['net']['mean'] > 0.,
                retention=min(t['zero']['private']['mean'] for t in (jp, es)) >= -.002)
