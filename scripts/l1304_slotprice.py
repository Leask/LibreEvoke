"""Price movement by slot variance without changing the query student."""

import numpy as np

from l1_encode import check
from l1216_companions import transfer
from l1246_intervene import lists, metrics
from l1292_rolerank import permute
from l1294_mixreach import outcomes
from l1301_scorecent import FIELDS, PILOT

ARMS = ('a', 'b', 'spread', 'fake_a', 'fake_b', 'greedy', 'base')


def variance(bank):
    mean = np.asarray(bank.mean(0)).ravel()
    second = np.asarray(bank.multiply(bank).mean(0)).ravel()
    return np.maximum(0., second - mean ** 2)


def prices(ids, moments):
    a, b = [v[ids] for v in moments]

    def shrink(v):
        mean = v.mean(1, keepdims=True)
        return .5 + .5 * np.divide(v, mean, out=np.ones_like(v), where=mean > 0.)

    a, b = shrink(a), shrink(b)
    return np.stack([a, b, np.ones_like(a), permute(ids, a), permute(ids, b)], axis=1)


def take(ids, cap, value, price, limit):
    """Ordered marginal gains, including deterministic handling of ties."""
    order = ids.argsort()
    slots = np.repeat(order, cap[order])
    check(0 < limit <= len(slots), 'Insufficient side')
    k = np.arange(len(slots)) - np.repeat(np.cumsum(cap[order]) - cap[order], cap[order])
    gains = value[slots] - price[slots] * ((k + .5) / cap[slots])
    threshold = np.partition(gains, -limit)[-limit]
    chosen = gains > threshold
    chosen[np.flatnonzero(gains == threshold)[:limit - chosen.sum()]] = True
    return np.bincount(slots[chosen], minlength=len(ids))


def allocate(ids, w, priority, price, original):
    unit = 2. ** max(-24, int(np.frexp(w.max())[1]) - 11)
    cap = np.floor(np.minimum(.25 * w, np.exp2(np.frexp(w)[1]) - w) / unit).astype(int)
    check(np.array_equal(transfer(ids, w, priority)[0], original), 'Greedy replay')
    limit = int(abs(original).sum() / (2 * unit))
    order = np.lexsort((ids, priority))
    cum = cap[order].cumsum()
    split = max(np.searchsorted(cum, limit) + 1, np.searchsorted(cum, cum[-1] // 2, side='right'))
    low, high = order[:split], order[split:]
    check((original[low] <= 0.).all() and (original[high] >= 0.).all(), 'Partition')
    centered = priority - priority.mean()
    z = centered / np.sqrt(np.mean(centered ** 2))
    check(np.isfinite(z).all() and (price > 0.).all(), 'Prices')
    out = np.zeros((len(price) + 2, len(w)))
    for i, p in enumerate(price):
        for sign, slots in ((-1, low), (1, high)):
            count = take(ids[slots], cap[slots], sign * z[slots], p[slots], limit)
            out[i, slots] = sign * unit * count
    out[-2] = original
    check((abs(out[:-1]).sum(1) == abs(original).sum()).all(), 'Movement')
    check(not out.sum(1).any() and (abs(out) <= .25 * w).all(), 'Capacity')
    check(np.array_equal(w + out, (w + out).astype('e')), 'FP16')
    return out


def policy(rows, design, coef, bank, original):
    n = len(rows['qi'])
    priority = np.einsum('qij,j->qi', design[:n], coef)
    price = prices(rows['qi'], bank)
    actions = [allocate(rows['qi'][q], rows['qw'][q].astype(float), priority[q], price[q], original[q])
               for q in range(n)]
    return np.stack(actions)


def stress(ids, steps, banks):
    result = []
    for i in range(PILOT):
        values = [(bank[:, ids[i]] @ steps[i].T).var(0) for bank in banks]
        result.append(np.stack(values))
    return np.stack(result)


def evaluate(rows, offsets, steps, paired, old):
    start, values = 0, []
    for h, (doc, grade) in enumerate(lists(rows)):
        block = offsets[start:start + len(grade)]
        start += len(grade)
        s = doc @ (rows['qw'][h].astype(float) + steps[h]).T
        values.append(np.stack([metrics(s + block[:, c, None], grade) for c in range(4)]))
    v = np.stack(values)
    check(np.allclose(v[:, :, -2], old[:len(v), :, 0], rtol=0., atol=1.e-12), 'Ranking replay')
    diff = (v - v[..., -1:, :]).mean((0, 1))
    win, net = outcomes(paired[:, :, :, 0, :].transpose(0, 1, 3, 2))
    extra = (paired[..., 1:, :] > 0.).sum((0, 2, 3)).mean(0)
    table = np.column_stack([diff, win.sum(0).mean(0), net.sum(0).mean(0), extra])
    learned = {k: dict(zip(FIELDS, a.tolist(), strict=True)) for k, a in zip(ARMS, table, strict=True)}
    return learned, v


def promote(table):
    for k in ('a', 'b'):
        r, g, b = table[k], table['greedy'], table['base']
        if not (r['ndcg'] > 0. and r['accuracy'] >= 0.
                and r['wins'] > b['wins'] and r['net'] > b['net'] and r['private'] >= b['private']
                and r['ndcg'] >= g['ndcg'] and r['private'] > g['private']):
            return False
        for c in (table['spread'], table['fake_' + k]):
            if not (r['ndcg'] > c['ndcg'] and r['wins'] >= c['wins']):
                return False
    return True
