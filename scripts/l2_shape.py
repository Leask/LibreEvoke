"""L2.74: fold-safe angular distillation with a finite human-loss constraint."""

import numpy as np
from scipy.optimize import minimize, nnls
from scipy.special import expit

from l2_depth_kd import P, RADIUS, checked

SEED = 27401
ARMS = ('Shape', 'Center', 'Wrong', 'Human', 'Free')
REFS = ('Hybrid', 'Semantic', 'Human', 'Wrong', 'Center')
BASES = ('Hybrid', 'Semantic', 'Lexical')
FIELDS = ('ndcg', 'recall', 'coverage', 'strict', 'order')


def partition(keys, k=5):
    """All incidences of any alias must remain together, transitively."""
    parent = list(range(len(keys)))

    def root(j):
        while parent[j] != j:
            parent[j] = parent[parent[j]]
            j = parent[j]
        return j

    seen = {}
    for i, row in enumerate(keys):
        for key in row:
            x, y = root(i), root(seen.setdefault(key, i))
            parent[max(x, y)] = min(x, y)
    ids, group, count = np.unique([root(i) for i in range(len(keys))],
                                  return_inverse=True, return_counts=True)
    checked(len(ids) >= k > 1, 'Too few groups')
    load = np.zeros(k, dtype=int)
    assignment = np.empty(len(ids), dtype=int)
    for g in np.argsort(-count, kind='stable'):
        j = int(load.argmin())
        assignment[g] = j
        load[j] += count[g]
    fold = assignment[group]
    checked(all(fold[i] == fold[seen[t]] for i, row in enumerate(keys) for t in row), 'Alias escape')
    return fold, group


def standard(x):
    centered = x - x.mean(axis=1, keepdims=True)
    sd = np.sqrt((centered ** 2).mean(axis=1, keepdims=True))
    checked(np.isfinite(sd).all() and sd.min() > 1.e-12, 'No dispersion')
    return centered / sd, sd


def angular(s, teacher):
    x, scale = standard(s)
    t, _ = standard(teacher)
    rho = (x * t).mean(axis=1, keepdims=True)
    return 1. - float(rho.mean()), (rho * x - t) / (scale * x.size)


def concordance(scores, teacher):
    lo, hi = np.triu_indices(len(scores), 1)
    relation = np.sign(scores[hi] - scores[lo]) * np.sign(teacher[hi] - teacher[lo])
    return float(.5 + .5 * relation.mean())


def losses(pairs, base, jac, truth, other):
    """The human scale is frozen at beta=0. A teacher may never relabel a preference."""
    w = np.concatenate([np.full(len(x), 1. / (len(x) * len(pairs))) for x in pairs])
    values = np.vstack(pairs)
    h, a = values[:, 0], values[:, 1:]
    matrix = jac.reshape(-1, P)
    targets = {'Wrong': standard(other)[0], 'Shape': standard(truth)[0]}

    def human(beta):
        margin = h + a @ beta
        return float(w @ np.logaddexp(0., -margin)), -a.T @ (w * expit(-margin))

    def auxiliary(beta, arm):
        if arm == 'Human':
            return 0., np.zeros(P)
        s = base + (matrix @ beta).reshape(base.shape)
        t = targets['Wrong' if arm == 'Wrong' else 'Shape']
        if arm == 'Center':
            diff = s - s.mean(axis=1, keepdims=True) - t
            loss, grad = .5 * np.mean(diff ** 2), (diff - diff.mean(axis=1, keepdims=True)) / diff.size
        else:
            loss, grad = angular(s, t)
        return float(loss), matrix.T @ grad.ravel()

    return human, auxiliary


def fit(human, auxiliary, arm):
    checked(arm in ARMS, 'Unknown arm')
    origin = np.zeros(P)
    initial = human(origin)[0]

    def objective(beta):
        h, g = human(beta)
        value, gradient = auxiliary(beta, arm)
        return h + value + .5 * (beta @ beta), g + gradient + beta

    constraints = [dict(type='ineq', fun=lambda x: RADIUS ** 2 - x @ x, jac=lambda x: -2. * x)]
    if arm != 'Free':
        constraints.append(dict(type='ineq', fun=lambda x: initial - human(x)[0], jac=lambda x: -human(x)[1]))
    result = minimize(objective, origin, jac=True, constraints=constraints, method='SLSQP',
                      options={'maxiter': 500, 'ftol': 1.e-12})
    checked(result.success and np.isfinite(result.x).all(), arm + ': ' + result.message)
    beta = result.x
    cost, grad = objective(beta)
    slack = [row['fun'](beta) for row in constraints]
    active = [row['jac'](beta) for row, v in zip(constraints, slack, strict=True) if v <= 1.e-7]
    residual = nnls(np.column_stack(active), grad)[1] if active else np.linalg.norm(grad)
    checked(min(slack) >= -1.e-9 and residual < 1.e-4, 'Feasibility or stationarity')
    return beta, dict(norm=float(np.linalg.norm(beta)), steps=int(result.nit), kkt=float(residual),
                      objective=float(cost), human_delta=float(human(beta)[0] - initial),
                      shape_delta=float(auxiliary(beta, 'Shape')[0] - auxiliary(origin, 'Shape')[0]))


def compare(scores, group):
    _, index = np.unique(group, return_inverse=True)
    counts = np.bincount(index)
    draws = np.random.default_rng(SEED).integers(len(counts), size=(4096, len(counts)))
    denom = counts[draws].sum(axis=1)
    stats = {}
    for name in BASES + ARMS[1:]:
        stats[name] = {}
        for key, v in zip(FIELDS, (scores['Shape'] - scores[name]).T, strict=True):
            reps = np.bincount(index, weights=v)[draws].sum(axis=1) / denom
            stats[name][key] = dict(mean=float(v.mean()), ci=np.quantile(reps, [.025, .975]).tolist(),
                                    better=int((v > 1.e-9).sum()), worse=int((v < -1.e-9).sum()))
    return stats


def decide(stats):
    rank = all(stats[k]['ndcg']['mean'] >= (.005 if k in REFS[:2] else .002)
               and stats[k]['ndcg']['ci'][0] > 0. for k in REFS)
    recall = all(stats[k]['recall']['ci'][0] >= -.002 for k in REFS)
    order = all(stats[k]['order']['ci'][0] > 0. for k in ('Hybrid', 'Wrong'))
    return dict(ranking=rank, recall=recall, teacher=order, advance=rank and recall and order)
