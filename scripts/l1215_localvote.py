"""Greedy conservative moves using only the two private comparisons."""

import numpy as np

from l1_encode import check
from l1211_separate import evidence, expected, normalized, trim

ARMS = ('base', 'human', 'native', 'reverse', 'null', 'global')


def ranks(h):
    """Twice the midrank up to an irrelevant additive constant."""
    return np.sign(h[:, None] - h[None, :]).sum(1).astype(int)


def path(ids, h, capacity, budget):
    delta = h[:, None, :] - h[:, :, None]
    lo, hi = delta.min(0), delta.max(0)
    i, j = np.where((lo >= 0) & (hi > 0))
    a = np.minimum(ids[i], ids[j])
    b = np.maximum(ids[i], ids[j])
    order = np.lexsort((b, a, -hi[i, j], -lo[i, j]))
    balance = np.zeros_like(capacity)
    edges = []
    for r in order:
        if not budget:
            break
        s, t = i[r], j[r]
        if balance[s] > 0 or balance[t] < 0:
            continue
        amount = min(budget, capacity[s] + balance[s], capacity[t] - balance[t])
        if amount:
            edges.append((s, t, amount))
            balance[s] -= amount
            balance[t] += amount
            budget -= amount
    return edges


def prefix_step(length, edges, size):
    z = np.zeros(length, dtype=np.int64)
    for s, t, room in edges:
        amount = min(room, size)
        z[s] -= amount
        z[t] += amount
        size -= amount
        if not size:
            break
    check(not size, 'Short path')
    return z


def moves(ids, w, source, cap):
    unit = 2. ** max(-24, int(np.frexp(w.max())[1]) - 11)
    room = np.minimum(w * .25, np.exp2(np.frexp(w)[1]) - w)
    capacity = np.floor(room / unit).astype(np.int64)
    budget = int(cap / unit)
    check(budget * unit == cap, 'Grid')
    h = np.stack([ranks(v) for v in source])
    arms = [path(ids, h * np.array([[1], [sign]]), capacity, budget) for sign in (1, -1)]
    amount = min(sum(e[2] for e in edges) for edges in arms)
    result = unit * np.stack([prefix_step(len(w), t, amount) for t in arms])
    check((abs(result).sum(1) == 2 * amount * unit).all(), 'Net movement')
    check((abs(result) <= room).all(), 'Room')
    check((result @ source[0] >= 0.).all(), 'Veto A')
    check((result @ source[1] * [1., -1.] >= 0.).all(), 'Veto B')
    return result


def select(arms, signs):
    index = (signs[:, 0] != signs[:, 1]).astype(int)
    return (arms[np.arange(len(arms)), index] * signs[:, :1])[:, None, :]


def decisions(ids, w, source, y, original):
    check((abs(y) == 1).all() and y.shape == (len(w), 2), 'Signs')
    amount = abs(original[:, 0]).sum(1) / 2.
    local = np.stack([moves(*r) for r in zip(ids, w, source, amount, strict=True)])
    budget = abs(local[:, 0]).sum(1) / 2.
    native = np.where((source * w[:, None, :]).sum(2) >= 0., 1, -1)
    human = select(local, y)
    control = []
    for i, (a, b) in enumerate(source):
        same = y[i, 0] == y[i, 1]
        ray = normalized(a) + (1 if same else -1) * normalized(b)
        base = original[i, 2 if same else 3]
        control.append(y[i, 0] * trim(base, ray, ids[i], budget[i]))
    choices = dict(base=np.zeros_like(human), human=human, native=select(local, native),
                   reverse=-human, null=np.concatenate([local, -local], axis=1))
    choices['global'] = np.stack(control)[:, None, :]
    for k, v in choices.items():
        after = v + w[:, None, :]
        check((after > 0.).all() and np.array_equal(after, after.astype('e')), 'FP16')
        check(not v.sum(2).any() and (abs(v) <= .25 * w[:, None, :]).all(), 'Bounds')
        if k != 'base':
            check((abs(v).sum(2) == 2 * budget[:, None]).all(), 'Budget')
    return choices, local, float(budget.sum() / amount.sum()) if amount.sum() else 0.


def evaluate(data):
    w, ids, source, target = evidence(data)
    y = data['labels']
    actions, local, fraction = decisions(ids, w, source, y, data['step'].astype(float))
    truth = np.column_stack([data['target'], -data['target']]).reshape(-1, 1)
    scores, changes, own = {}, {}, {}
    saved = dict(local=local.astype('f'), control=actions['global'][:, 0].astype('f'))
    check(np.array_equal(saved['local'], local), 'Local storage')
    check(np.array_equal(saved['control'], actions['global'][:, 0]), 'Control storage')
    for k in ARMS:
        v = w[:, None, :] + actions[k]
        m = (v * target[:, None, :]).sum(2) * truth
        saved['margin_' + k] = m
        result = expected(m)
        scores[k] = result.sum(0).tolist()
        if k == 'base':
            before = result[:, 0]
        correct = result[:, 0]
        changes[k] = [float(correct @ (1 - before)), float((1 - correct) @ before)]
        hit = (v[:, :, None, :] * source[:, None, :, :]).sum(3) * y[:, None, :] > 0.
        own[k] = float(hit.mean(1).sum())
    check(own['human'] >= own['base'], 'Source damage')
    gate = {k: bool(np.all(np.array(scores['human'][:2]) > scores[k][:2])) for k in ARMS if k != 'human'}
    return dict(n=len(truth) // 2, active=int((local[:, 0] != 0.).any(1).sum()), fraction=fraction,
                scores=scores, changes=changes, own=own, gate=gate, passed=all(gate.values())), saved
