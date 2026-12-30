"""Human-only net-win supervision and two-way held-pool checks."""

import numpy as np
import torch

from l2_jp_replay import paired

ARMS = ('Wins', 'Stop', 'Logistic')
FOLDS = ('A', 'B')


def objective(scores, y, arm):
    if scores.ndim != 1 or scores.shape != y.shape or arm not in ARMS:
        raise ValueError('Expected a graded slate and a known arm')
    z = scores.double()
    u = z - z.mean()
    i, j = torch.where(y[:, None] > y)
    length = torch.linalg.vector_norm(u)
    if not len(i) or not (0 < length.item() < float('inf')):
        raise ValueError('No usable comparison or score variation')
    if arm == 'Logistic':
        return torch.nn.functional.softplus(z[j] - z[i]).mean()
    # The sum of strict margins equals the dot product with signed win counts.
    edges = (y[:, None] > y).double()
    wins = edges.sum(1) - edges.sum(0)
    denom = length.detach() if arm == 'Stop' else length
    return -(u @ wins) / (denom * torch.linalg.vector_norm(wins))


def judge(folds, work):
    if set(folds) != set(FOLDS) or set(work) != set(FOLDS):
        raise ValueError('Both directions required')
    controls = ('zero', 'Logistic', 'Stop')
    arms = (*controls, 'Wins')
    pooled = {arm: tuple(np.concatenate([folds[f][arm][i] for f in FOLDS])
                         for i in range(3)) for arm in arms}
    changes = {name: {arm: paired(data, 'Wins', arm) for arm in controls}
               for name, data in {**folds, 'pooled': pooled}.items()}
    checks = dict(
        gain=min(changes['pooled'][a]['ndcg']['mean'] for a in controls) >= .001,
        lower=changes['pooled']['zero']['ndcg']['ci'][0] > 0.,
        directions=min(changes[f][a]['ndcg']['mean'] for f in FOLDS
                       for a in ('zero', 'Logistic')) >= 0.,
        retention=min(changes[f]['zero'][k]['mean'] for f in FOLDS
                      for k in ('coverage', 'strict')) >= -.002,
        cost=max(work[f]['Wins'][k] / work[f]['zero'][k] for f in FOLDS
                 for k in ('count', 'mean', 'p95')) <= 1.02)
    return dict(checks=checks, effects=changes, advance=all(checks.values()))
