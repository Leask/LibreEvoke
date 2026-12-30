"""Count independent opportunities for a first-step gate, TRAIN only."""

import numpy as np

from l1_encode import check
from l1242_stopbound import FLOOR

# Rows: 00, 01, 10, 11. Entries are action indices for each side.
ACTIONS = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
DEFAULTS = ('off', 'on')
POLICIES = ('gain', 'veto')


def outcomes(m):
    n = len(m)
    left, right = (m[:, s, ACTIONS[:, s]] for s in range(2))
    wins = ((left[:, :, 0] > 0) & (right[:, :, 0] > 0)).astype(int)
    losses = (left[:, :, 0] < 0) & (right[:, :, 0] < 0)
    private = (left[:, :, 1:] > 0).sum(2) + (right[:, :, 1:] > 0).sum(2)
    check(wins.shape == (n, 4), 'Actions')
    return np.stack([wins, wins - losses, private], axis=2)


def best(scores, available, default):
    legal = (available[:, None, :] | (ACTIONS[None] == default)).all(2)
    best = np.where(legal[:, :, None], scores[:, :, :2], -2).max(1)
    check((legal & (scores[:, :, :2] == best[:, None]).all(2)).any(1).all(), 'Joint extrema')
    return dict(w=int(best[:, 0].sum()), p=int(best[:, 1].sum()))


def null(cost, enabled):
    _, idx = np.unique(cost.ravel(), return_inverse=True)
    idx = idx.ravel()
    size = np.bincount(idx)[idx].reshape(cost.shape)
    active = np.bincount(idx, weights=enabled.ravel())[idx].reshape(cost.shape)
    p, q = (active / size).T
    both = p * q
    same = cost[:, 0] == cost[:, 1]
    k = active[same, 0]
    both[same] = p[same] * (k - 1) / (size[same, 0] - 1)
    prob = np.column_stack([1 - p - q + both, q - both, p - both, both])
    check((prob >= -1.e-12).all() and np.allclose(prob.sum(1), 1), 'Probabilities')
    check(np.isclose((p + q).sum(), enabled.sum()), 'Count')
    check(np.isclose((p * cost[:, 0] + q * cost[:, 1]).sum(), cost[enabled].sum()), 'Mass')
    return prob, int(((active > 0) & (active < size)).sum())


def tabulate(direction, flags):
    # Negative, zero, positive by none, gain, loss, conflict.
    cells = []
    for s in (-1, 0, 1):
        cells.append([int(((direction == s) & (flags == i)).sum()) for i in range(4)])
    return cells


def evaluate(m, step):
    n = len(m)
    check(m.shape == (n, 2, 2, 3) and np.isfinite(m).all(), 'Shape')
    check(step.shape == (n, 2, 64) and (step.sum(2) == 0).all(), 'Steps')
    mass = abs(step).sum(2) * 2 ** 24
    cost = mass.astype(np.int64)
    check(np.array_equal(mass, cost) and (cost > 0).all(), 'FP16 grid')
    scores = outcomes(m)
    main = m[:, :, :, 0]
    shared = np.sign(np.sign(main[:, :, 1]) - np.sign(main[:, :, 0]))
    possible = (main > 0).any(2)[:, ::-1]
    change = (main[:, :, 1] > 0).astype(int) - (main[:, :, 0] > 0).astype(int)
    dual = change * possible
    side = m[:, :, :, 1:] > 0
    diff = side[:, :, 1].astype(int) - side[:, :, 0].astype(int)
    flags = (diff > 0).any(2).astype(int) + 2 * (diff < 0).any(2)
    exposed = flags != 0
    masks = {'gain': flags == 1, 'veto': flags != 2}
    saved = dict(cost=cost, signals=np.stack([shared, dual, flags], axis=2),
                 outcomes=scores, masks=np.stack(list(masks.values()), axis=2))
    bounds = {k: best(scores, exposed, j) for j, k in enumerate(DEFAULTS)}
    bounds['all'] = best(scores, np.ones_like(exposed), 0)
    base = dict(zip(('w', 'p', 'private'), scores[:, 0].sum(0).tolist()))
    policies = {}
    for key, enabled in masks.items():
        prob, exchangeable = null(cost, enabled)
        saved['null_' + key] = prob
        observed = scores[np.arange(n), 2 * enabled[:, 0] + enabled[:, 1]].sum(0)
        expected = (prob[:, :, None] * scores).sum((0, 1))
        qualifies = (observed[0] >= base['w'] + FLOOR and observed[2] >= base['private']
                     and (observed[:2] > expected[:2] + 1.e-9).all())
        policies[key] = dict(active=int(enabled.sum()), mass=int(cost[enabled].sum()),
                             exchangeable=exchangeable, actual=observed.tolist(),
                             matched=expected.tolist(), clears=bool(qualifies))
    episodes = {k: int(v.any(1).sum()) for k, v in {
        'shared': shared != 0, 'dual': dual != 0, 'private': exposed,
        'dual_private': (dual != 0) & exposed, 'shared_private': (shared != 0) & exposed,
        'dual_gain': dual > 0, 'dual_loss': dual < 0}.items()}
    return dict(n=n, base=base, shared=tabulate(shared, flags), dual=tabulate(dual, flags),
                ties=int((main == 0).sum()), episodes=episodes,
                bounds=bounds, policies=policies), {k: v.astype(float) for k, v in saved.items()}


def decision(history):
    def room(h, key):
        return h['bounds'][key]['w'] >= h['base']['w'] + FLOOR

    opportunity = [k for k in DEFAULTS if all(room(h, k) for h in history.values())]
    passes = [k for k in POLICIES if all(h['policies'][k]['clears'] for h in history.values())]
    return dict(defaults=opportunity, passes=passes, proceed=bool(opportunity and passes))
