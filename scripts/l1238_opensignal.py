"""Opening utility and sign across disjoint comparisons of one query."""

import numpy as np

from l1_encode import check
from l1211_separate import evidence
from l1216_companions import transfer
from l1228_slotreach import best_permutations

SEED = 123801
DRAWS = 2000
MINIMUM = 64
METRICS = ('chosen', 'matched', 'position', 'direction', 'native', 'advantage')


def geometry(weights, step):
    unit = 2. ** max(-24, int(np.frexp(weights.max())[1]) - 11)
    space = np.minimum(.25 * weights, np.exp2(np.frexp(weights)[1]) - weights)
    cap = np.floor(space / unit) * unit
    fit = (abs(step[step != 0.])[None, :] <= cap[:, None]).sum(1)
    return cap, np.where(step == 0., fit, 0)


def utility(step, gap, cap):
    """A new slot can improve a local optimum only via a cycle through it."""
    use = step != 0.
    best = np.zeros((2, len(step)))
    if not use.any():
        return 0., best
    rows = best_permutations(step, gap, cap, True)
    local = (rows @ gap).max()
    for row in rows:
        x, h = row[use], gap[use]
        # i takes j's amount; the last slot in the path accepts zero.
        gain = h[:, None] * (x[None, :] - x[:, None])
        edges = np.where(abs(x)[None, :] <= cap[use, None], gain, -np.inf)
        tail = -h * x
        for _ in range(len(x)):
            val = (edges + tail[None, :]).max(1)
            if np.array_equal(val, tail):
                break
            tail = val
        else:
            raise ValueError('Nonoptimal local assignment')
        value = gap[:, None] * x[None, :] + tail + (row @ gap - local)
        feasible = (~use[:, None]) & (abs(x)[None, :] <= cap[:, None])
        for i, mask in enumerate((x > 0., x < 0.)):
            opt = np.where(feasible & mask, value, 0.).max(1)
            best[i] = np.maximum(best[i], opt)
    return local, best


def normalize(gains):
    peak = gains.max(axis=(-2, -1), keepdims=True)
    scaled = gains / np.where(peak > 0., peak, 1.)
    return scaled.max(-2), scaled[..., 0, :] - scaled[..., 1, :]


def responses(gains, bins, base):
    u, d = normalize(gains)
    private = u[:, 1:].mean(1)
    top = private.max(1, keepdims=True)
    picks = (private == top) & (top > 0.)
    votes = picks / np.maximum(1, picks.sum(1, keepdims=True))
    check(not (picks & (bins == 0)).any(), 'Ineligible vote')
    reference = np.zeros_like(private)
    for i, selected in enumerate(picks):
        for b in np.unique(bins[i, selected]):
            mask = bins[i] == b
            reference[i, mask] = u[i, 0, mask].mean()
    sign = np.sign(d[:, 1:].sum(1))
    native = np.sign((d[:, 1:] * np.sign(base[:, 1:, None])).sum(1))
    chosen = (votes * u[:, 0]).sum(1)
    matched = (votes * reference).sum(1)
    actual = (votes * sign * d[:, 0]).sum(1)
    control = (votes * native * d[:, 0]).sum(1)
    return np.stack([chosen, matched, chosen - matched, actual, control, actual - control], axis=1)


def summary(gains, bins, base, local):
    peak = gains.max(axis=(-2, -1))
    nonflat = peak > 0.
    both = nonflat[:, 0] & nonflat[:, 1:].any(1)
    units = int(both.reshape(-1, 2).any(1).sum())
    high = local + peak
    fix = (base < 0.) & (base + local <= 0.) & (base + high > 0.)
    harm = (base > 0.) & (base - local > 0.) & (base - high <= 0.)
    values = responses(gains, bins, base)
    episode = values.reshape(-1, 2, len(METRICS)).mean(1)
    means = np.random.default_rng(SEED).choice(episode, size=(DRAWS, len(episode)), axis=0).mean(1)
    lower = np.quantile(means, .05, axis=0, method='lower')
    miss = base[:, 0] < 0.
    errors = values[miss].mean(0) if miss.any() else np.zeros(len(METRICS))
    position = units >= MINIMUM and lower[2] > 0. and errors[2] > 0.
    signed = position and min(lower[3], lower[5], errors[3]) > 0.
    out = dict(nonflat=nonflat.sum(0).tolist(), both=int(both.sum()), episodes=units,
               all_three=int(nonflat.all(1).sum()), mistakes=int(miss.sum()),
               fix=fix.sum(0).tolist(), harm=harm.sum(0).tolist(),
               mean=values.mean(0).tolist(), lower=lower.tolist(), errors=errors.tolist(),
               position=bool(position), signed=bool(signed))
    return out, values


def evaluate(data):
    w, ids, extra, main = evidence(data)
    y = np.column_stack([data['target'], -data['target']]).reshape(-1, 1)
    gap = np.concatenate([(main * y)[:, None, :], extra * data['labels'][:, :, None]], axis=1)
    raw = np.stack([transfer(j, v, v)[0] for j, v in zip(ids, w, strict=True)])
    n = len(w) // 2
    base = (w[:, None, :] * gap).sum(2)
    local = np.empty_like(base)
    gains = np.empty((len(w), 3, 2, 64))
    bins = np.empty_like(w)
    for i, (weight, step) in enumerate(zip(w, raw, strict=True)):
        cap, bins[i] = geometry(weight, step)
        for k in range(3):
            local[i, k], gains[i, k] = utility(step, gap[i, k], cap)
    result, stats = summary(gains, bins, base, local)
    out = dict(raw=raw, base=base, local=local, gains=gains, bins=bins, stats=stats)
    return result, {k: v.reshape(n, 2, -1) for k, v in out.items()}
