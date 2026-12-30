"""Exact attainable loss rescues and win gains at frozen movement."""

import numpy as np

from l1_encode import check
from l1211_separate import evidence
from l1228_slotreach import best_permutations

KEYS = ('raw', 'pooled', 'support', 'correction', 'balanced')
SIGNS = np.array([[1., 1.], [1., -1.], [-1., 1.], [-1., -1.]])


def certificate(step, gap, cap, unit):
    """Bound improvement by potentials for legal reassignment edges."""
    d = np.rint(gap * 2 ** 24).astype(np.int64)
    s = np.rint(step / unit).astype(np.int64)
    check(np.array_equal(d / 2 ** 24, gap) and np.array_equal(s * unit, step), 'Grid')
    check(len(s) <= 64 and abs(s).max() <= 2048 and abs(d).max() < 2 ** 42, 'Scale')
    check((abs(step) <= cap).all(), 'Capacity')
    # Slot i takes the increment currently at j; cycles are permutations.
    gain = d[:, None] * (s[None, :] - s[:, None])
    edges = np.where(abs(step)[None, :] <= cap[:, None], gain, -(2 ** 61))
    pot = np.zeros(len(s), dtype=np.int64)
    for _ in range(len(s)):
        update = (pot[:, None] + edges).max(0)
        if np.array_equal(update, pot):
            return pot
        pot = update
    raise ValueError('Improving cycle')


def optimal(w, gap, raw):
    unit = 2. ** max(-24, int(np.frexp(w.max())[1]) - 11)
    cap = np.floor(np.minimum(.25 * w, np.exp2(np.frexp(w)[1]) - w) / unit) * unit
    action = best_permutations(raw, gap, cap, False)
    pot = np.stack([certificate(v, gap, cap, unit) for v in action])
    best = action[np.argmax(action @ gap)]
    both = w + np.stack([best, -best])
    check(np.array_equal(both, both.astype('e')) and (both > 0.).all(), 'FP16')
    return action, pot, both @ gap


def metrics(base, after, subset):
    win = (base > 0.).all(1)
    loss = (base < 0.).all(1)
    w = (after > 0.).all(-1)
    l = (after < 0.).all(-1)
    cases = dict(add=w & ~win, drop=~w & win, rescue=~l & loss, harm=l & ~loss)
    s = {k: float(v[:, subset].sum() / len(after)) for k, v in cases.items()}
    s['dw'] = s['add'] - s['drop']
    s['dp'] = s['dw'] + s['rescue'] - s['harm']
    return s


def summarize(base, bounds, actions):
    sign = base.sum(1)
    check((sign != 0).all(), 'No native ties')
    out = {}
    for k, use in [('positive', sign > 0), ('negative', sign < 0)]:
        info = dict(n=int(use.sum()), wins=int((base[use] > 0.).all(1).sum()),
                    losses=int((base[use] < 0.).all(1).sum()),
                    ceiling=metrics(base, bounds[None, :, :, 0], use),
                    floor=metrics(base, bounds[None, :, :, 1], use))
        for arm, m in actions.items():
            variants = base + SIGNS[:, None] * (m - base)
            check((variants <= bounds[:, :, 0]).all() and (variants >= bounds[:, :, 1]).all(), 'Range')
            info[arm] = dict(actual=metrics(base, variants[:1], use),
                             fair=metrics(base, variants, use),
                             best=metrics(base, variants.max(0, keepdims=True), use))
        out[k] = info
    neg, pos = out['negative'], out['positive']
    out['few_wins'] = neg['ceiling']['add'] < pos['ceiling']['add']
    out['little_sign'] = 2 * neg['correction']['best']['rescue'] < neg['ceiling']['rescue']
    return out


def evaluate(data, previous):
    n = len(data['target'])
    w, _, _, h = evidence(data)
    y = np.column_stack([data['target'], -data['target']]).reshape(-1, 1)
    gap = h * y
    base = (w * gap).sum(1).reshape(n, 2)
    check(np.array_equal(base, previous['margin_base'][:n].reshape(n, 2)), 'Base')
    raw = previous['step_raw'][:n].reshape(-1, 64)
    items = [optimal(*v) for v in zip(w, gap, raw, strict=True)]
    actions, potentials, bounds = [np.stack(v).reshape(n, 2, 2, -1) for v in zip(*items, strict=True)]
    bounds = bounds[..., 0]
    actual = {}
    for key in KEYS:
        step = previous['step_' + key][:n].reshape(-1, 64)
        m = ((w + step) * gap).sum(1).reshape(n, 2)
        check(np.array_equal(m, previous['margin_' + key][:n].reshape(n, 2)), 'Frozen action')
        actual[key] = m
    return summarize(base, bounds, actual), dict(actions=actions, potentials=potentials, bounds=bounds)
