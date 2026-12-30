"""Source-only matched moves and paired target expectations."""

import numpy as np

from l1_encode import check
from l1202_crosscodes import unpack
from l1207_pairedstep import transport

CHUNK = 16
CONTROL = ('base', 'one', 'null', 'native', 'reverse')
ARMS = ('human', *CONTROL)


def normalized(h):
    value = h - h.mean()
    norm = np.linalg.norm(value)
    return value / norm if norm else value


def trim(x, h, ids, budget):
    """Retain the most useful positive and negative quanta separately."""
    order = np.lexsort((ids, h))
    out = np.zeros_like(x)
    for sign, ix in [(1., order[::-1]), (-1., order)]:
        size = (sign * x[ix]).clip(min=0.)
        total = np.cumsum(size)
        kept = np.clip(budget - (total - size), 0., size)
        out[ix] += sign * kept
    check(out.sum() == 0. and abs(out).sum() == 2. * budget, 'Mass')
    return out


def steps(w, h, ids):
    """Compute all control steps without reading any preference labels."""
    a, b = map(normalized, h)
    rays = (a, b, a + b, a - b)
    raw = [transport(w, r, ids) for r in rays]
    budget = min(abs(x).sum() for x in raw) / 2.
    result = np.stack([trim(x, r, ids, budget) for x, r in zip(raw, rays, strict=True)])
    for sign in (1., -1.):
        after = w + sign * result
        check((after > 0.).all() and np.array_equal(after, after.astype('e')), 'Storage')
    return result


def joint(step, y):
    rows = np.arange(len(step))
    idx = 2 + (y[:, 0] != y[:, 1]).astype(int)
    return step[rows, idx] * y[:, :1]


def decisions(w, ids, source, y):
    check(y.shape == (len(w), 2) and (abs(y) == 1).all(), 'Ratings')
    step = np.stack([steps(*r) for r in zip(w, source, ids, strict=True)])
    native = np.where((source * w[:, None, :]).sum(2) >= 0., 1, -1)
    best = joint(step, y)
    actions = dict(human=best[:, None, :], reverse=-best[:, None, :],
                   base=np.zeros_like(best[:, None, :]), native=joint(step, native)[:, None, :],
                   one=step[:, :2] * y[:, :, None], null=np.concatenate([step[:, 2:], -step[:, 2:]], 1))
    for name, change in actions.items():
        if name != 'base':
            check((abs(change).sum(2) == abs(best).sum(1, keepdims=True)).all(), 'Budget drift')
    return actions, step, native


def expected(margins):
    """Average over the Cartesian product of the two queries' choices."""
    check(len(margins) % 2 == 0 and np.isfinite(margins).all(), 'Paired scores')
    good = (margins > 0.).mean(1).reshape(-1, 2)
    bad = (margins < 0.).mean(1).reshape(-1, 2)
    win, lost = good.prod(1), bad.prod(1)
    return np.column_stack([win, win - lost, lost, good.sum(1)])


def evidence(data):
    n = len(data['target'])
    ids, w = data['qi'], data['qw'].astype(float)
    check(ids.shape == (2 * n, 64) and (ids >= 0).all(), 'Width')
    unpack(ids, w)
    d = unpack(data['di'], data['dw'])
    check(d.shape[0] == 10 * n and np.diff(d.indptr).min() > 0, 'Documents')

    def gap(i):
        return d[i[:, None], ids].toarray() - d[(i + 1)[:, None], ids].toarray()

    rows = np.arange(2 * n)
    left = rows // 2 * 10
    private = left + 2 + rows % 2 * 4
    source = np.stack([gap(private), gap(private + 2)], axis=1)
    return w, ids, source, gap(left)


def evaluate(data):
    w, ids, source, target = evidence(data)
    y = data['labels']
    actions, step, native = decisions(w, ids, source, y)
    check((abs(data['target']) == 1).all(), 'Target')
    truth = np.column_stack([data['target'], -data['target']]).reshape(-1, 1)
    scores, subset, archive = {}, {}, dict(step=step.astype('f'), native=native)
    check(np.array_equal(archive['step'], step), 'Step storage')
    for k, x in actions.items():
        after = (w[:, None, :] + x).astype('e').astype(float)
        m = (after * target[:, None, :]).sum(2) * truth
        archive['margin_' + k] = m
        values = expected(m)
        scores[k] = values.sum(0).tolist()
        subset[k] = values[data['clean']].sum(0).tolist()
    own = {}
    for k in ('base', 'human', 'native'):
        v = w + actions[k][:, 0]
        own[k] = int((((v[:, None, :] * source).sum(2) * y) > 0.).sum())
    dx = abs(step[:, 0]).sum(1)
    gate = {k: bool(np.all(np.array(scores['human'][:2]) > scores[k][:2])) for k in CONTROL}
    return dict(n=len(w) // 2, active=int((dx > 0.).sum()), mass=float(dx.sum() / w.sum()),
                disagree=int((native != y).sum()), own=own, scores=scores, gate=gate,
                neither=int(data['clean'].sum()), subset=subset, passed=all(gate.values())), archive
