"""TRAIN-only per-inversion cost certificates. No file or evaluation access."""

from collections import Counter
from typing import NamedTuple

import numpy as np
from scipy.optimize import linprog

from l3_supply import require
from l3_train_exposure import (
    DISCOUNT, FLAT, FLOOR, anchored_guard, exposure, guard, margins,
)


TARGET = 1.e-4
EPS = 1.e-7
LIMIT = 12
ARMS = ('human', 'mass', 'rank', 'flat')


class Problem(NamedTuple):
    p: np.ndarray
    impacts: np.ndarray
    offset: np.ndarray
    signs: np.ndarray
    old: np.ndarray
    initial: float
    dominated: tuple
    pairs: tuple


class Result(NamedTuple):
    status: str
    lower: float
    upper: float
    proposals: int
    witness: np.ndarray


def problem(weights, hits, lexical, signs, alpha, temperature):
    """Collapse the free query to its live keys in normalized mass coordinates."""
    w, a, b = (np.asarray(x, dtype=float) for x in (weights, hits, lexical))
    require(w.ndim == 1 and b.ndim == 1 and len(b) >= 5
            and a.shape == (len(b), len(w)) and (w > 0.).any()
            and min(alpha, temperature) > 0.
            and all(np.isfinite(x).all() and np.min(x) >= 0.
                    for x in (w, a, b, alpha, temperature)), 'Invalid scale or bank')
    keys = w > 0.
    p = w[keys] / w.sum()
    impacts = a[:, keys] * (w.sum() / temperature)
    offset = b * (alpha / temperature)
    # Preserve the frozen scoring order, including exact cutoff ties.
    semantic = a[:, keys] @ w[keys]
    old = (semantic + alpha * b) / temperature
    require(np.isfinite(old).all() and (p > 0.).all(), 'Invalid normalization')
    initial, _ = margins(old, signs)
    high = np.array([0, 2]) + (signs < 0)
    pairs = [(i, j) for i in high for j in high ^ 1]
    pairs.extend((i, 4) for i in range(4))
    dominated = tuple(bool(semantic[i] <= semantic[j] and b[i] <= b[j])
                      for i, j in pairs[:4])
    return Problem(p, impacts, offset, signs, old, initial, dominated, tuple(pairs))


def exposure_price(data, pair, flat):
    """The two positions alone give a valid bound at the required margin."""
    win, lose = pair
    keep = data.old > 0.
    e = np.zeros(len(keep))
    e[keep] = exposure(data.old[keep], FLAT if flat else DISCOUNT)
    return float((e[lose] - e[win]) * (data.old[lose] - data.old[win] + 2. * TARGET))


def scores(data, q):
    result = data.old + data.impacts @ (q - data.p)
    require(np.allclose(result, data.impacts @ q + data.offset,
                        rtol=1.e-10, atol=1.e-12), 'Affine replay')
    return result


def evaluate(data, q, arm):
    """Value relative to staying put; subgradient omits TV (handled exactly)."""
    current = scores(data, q)
    loss, grad = margins(current, data.signs)
    if arm in ('flat', 'rank'):
        penalty, change = guard(data.old, current, flat=arm == 'flat')
        loss += penalty
        grad += change
    value = loss - data.initial
    cost = 0. if arm == 'human' else .5 * np.abs(q - data.p).sum()
    slope = grad @ data.impacts
    require(np.isfinite(value) and np.isfinite(slope).all(), 'Invalid cut')
    return float(value + cost), (float(value - slope @ (q - data.p)), slope)


def lower_price(p, slope, tv):
    """Minimize slope dot (q-p) + tv * TV. All moved mass can use one sink."""
    return float((1. - FLOOR) * (p @ np.minimum(0., slope.min() + tv - slope)))


def proposal(p, diff, need, planes, tv):
    """LP prices are only suggestions. Reconstruct a bound on the simplex."""
    n = len(p)
    intercept = np.asarray([b for b, _ in planes])
    cuts = np.stack([g for _, g in planes])
    # Variables: mass change, positive part of change, epigraph.
    a = np.zeros((1 + len(planes) + n, 2 * n + 1))
    a[0, :n] = -diff
    a[1:-n, :n] = cuts
    a[1:-n, -1] = -1.
    a[-n:, :n] = np.eye(n)
    a[-n:, n:2 * n] = -np.eye(n)
    bounds = [(lo, None) for lo in (FLOOR - 1.) * p]
    bounds += [(0., None)] * n + [(None, None)]
    sol = linprog(
        np.r_[np.zeros(n), np.full(n, tv), 1.], a,
        np.r_[-need, -intercept, np.zeros(n)],
        np.r_[np.ones(n), np.zeros(n + 1)][None], [0.],
        bounds=bounds, method='highs-ds',
        options=dict(primal_feasibility_tolerance=1.e-9,
                     dual_feasibility_tolerance=1.e-9),
    )
    if not sol.success:
        return None
    prices = np.maximum(0., -sol.ineqlin.marginals)
    mix = prices[1:-n]
    require(np.isfinite(prices).all() and np.isfinite(sol.x).all()
            and mix.sum() > 0., 'Invalid numerical proposal')
    mix = mix / mix.sum()
    # Subtract price * (improvement - need), nonpositive on a repair.
    slope = mix @ cuts - prices[0] * diff
    bound = mix @ intercept + prices[0] * need + lower_price(p, slope, tv)
    require(np.isfinite(bound), 'Invalid lower bound')
    return p + sol.x[:n], float(bound)


def witness(p, trial, best, diff, need):
    """Reconstruct feasibility rather than accepting a solver tolerance."""
    free = np.maximum(0., trial - FLOOR * p)
    require(free.sum() > 0., 'No free mass')
    q = FLOOR * p + (1. - FLOOR) * free / free.sum()
    margin = diff @ (q - p) - need
    if margin < 1.e-9:
        extra = diff @ (best - p) - need
        require(extra >= EPS / 2., 'Unstable margin')
        part = (1.e-9 - margin) / (extra - margin)
        q = q + part * (best - q)
    require((q > 0.).all() and (q >= FLOOR * p - 1.e-13).all()
            and abs(q.sum() - 1.) < 1.e-12 and diff @ (q - p) >= need,
            'Unverified witness')
    return q


def solve(data, pair, arm, limit=LIMIT):
    """Only call for strictly inverted pairs with strictly reachable target."""
    win, lose = pair
    p = data.p
    diff = data.impacts[win] - data.impacts[lose]
    gap = data.old[lose] - data.old[win]
    need = gap + TARGET
    best = FLOOR * p
    best[diff.argmax()] += 1. - FLOOR
    require(arm in ARMS and gap > 0. and 0 <= limit <= LIMIT
            and diff @ (best - p) > need + EPS, 'Not an interior repair')
    tv = float(arm != 'human')
    _, cut = evaluate(data, p, arm)
    planes = [cut]
    swap = exposure_price(data, pair, arm == 'flat') if arm in ('rank', 'flat') else 0.
    low = swap + max(-data.initial, lower_price(p, cut[1], tv))
    high = np.inf
    point = None
    trial = p
    for step in range(limit + 1):
        if step:
            item = proposal(p, diff, need, planes, tv)
            if item is None:
                break
            trial, bound = item
            low = max(low, bound)
        q = witness(p, trial, best, diff, need)
        current = scores(data, q)
        require(current[win] - current[lose] >= TARGET, 'Unrepaired witness')
        value, plane = evaluate(data, q, arm)
        planes.append(plane)
        if value < high:
            high, point = value, q
        require(low <= high + EPS / 10., 'Contradictory objective bounds')
        if high < -EPS or low > EPS:
            break
    status = 'gain' if high < -EPS else 'refusal' if low > EPS else 'unresolved'
    return Result(status, float(low), high, step, point)


def context(data):
    """Potential spans only. Different outsiders need not share a maximizer."""
    rest = data.impacts[5:]
    low = data.old[5:] - (1. - FLOOR) * (rest @ data.p)
    high = low + (1. - FLOOR) * rest.max(axis=1)
    low = low + (1. - FLOOR) * rest.min(axis=1)
    cutoff = np.partition(data.old, -10)[-10] if len(data.old) >= 10 else 0.
    return dict(mutable=int(np.count_nonzero(high - low > EPS)),
                positive_cutoff=bool(cutoff > 0.),
                possible_entries=int(np.count_nonzero(
                    (data.old[5:] < cutoff) & (high > cutoff + EPS))))


def assess(data, pair):
    """One inversion. No other win is constrained or silently credited."""
    i, j = pair
    diff = data.impacts[i] - data.impacts[j]
    gap = data.old[j] - data.old[i]
    require(pair in data.pairs[:4] and gap > 0., 'Expected a strict fine error')
    reach = float((1. - FLOOR) * (diff.max() - diff @ data.p) - gap)
    if reach <= TARGET + EPS:
        if reach < -EPS:
            reason = 'no_tie'
        elif EPS < reach < TARGET - EPS:
            reason = 'short_margin'
        else:
            reason = 'boundary'
        return dict(geometry=reason, best_margin=reach)
    costs = {a: solve(data, pair, a) for a in ARMS}
    result = dict(geometry='reachable', best_margin=reach)
    for a, value in costs.items():
        result[a] = dict(status=value.status, lower=value.lower, upper=value.upper,
                         proposals=value.proposals)
    for a, b in [('human', 'mass'), ('mass', 'flat'), ('mass', 'rank')]:
        require(costs[a].lower <= costs[b].upper + EPS, 'Non-monotone bounds')
        result[b + '_specific'] = (costs[a].status == 'gain'
                                   and costs[b].status == 'refusal')
    if costs['mass'].status == 'gain':
        current = scores(data, costs['mass'].witness)
        result['anchored_active'] = bool(anchored_guard(data.old, current)[0] > EPS)
        result['broken'] = sum(1 for win, lose in data.pairs
                               if data.old[win] > data.old[lose]
                               and current[win] <= current[lose])
    return result


def diagnose(data):
    errors = [dict(assess(data, pair), dominated=flag)
              for pair, flag in zip(data.pairs[:4], data.dominated, strict=True)
              if data.old[pair[0]] < data.old[pair[1]]]
    _, slope = evaluate(data, data.p, 'human')[1]
    return dict(price=float(np.ptp(slope)), context=context(data), errors=errors)


def summarize(rows):
    counts = Counter()
    for row in rows:
        errors = row['errors']
        counts['topics'] += 1
        counts['price_below_one'] += int(row['price'] < 1. - EPS)
        counts['with_outside_movement'] += int(row['context']['mutable'] > 0)
        counts['with_possible_entry'] += int(row['context']['possible_entries'] > 0)
        counts['positive_tenth'] += int(row['context']['positive_cutoff'])
        counts['mutable_background'] += row['context']['mutable']
        counts['possible_entries'] += row['context']['possible_entries']
        counts['errors'] += len(errors)
        if not errors:
            continue
        counts['affected_topics'] += 1
        for arm in ARMS[1:]:
            flags = [e.get(arm + '_specific', False) for e in errors]
            counts[arm + '_specific'] += sum(flags)
            counts[arm + '_any'] += int(any(flags))
            counts[arm + '_all'] += int(all(flags))
        for e in errors:
            counts[e['geometry']] += 1
            group = 'dominated' if e['dominated'] else 'split'
            counts[group] += 1
            counts[group + '_' + e['geometry']] += 1
            if e['geometry'] != 'reachable':
                continue
            for arm in ARMS:
                counts[arm + '_' + e[arm]['status']] += 1
                counts[group + '_' + arm + '_' + e[arm]['status']] += 1
                if e.get(arm + '_specific'):
                    counts[group + '_' + arm + '_specific'] += 1
                counts['proposals'] += e[arm]['proposals']
            counts['mass_witness_guard_active'] += int(e.get('anchored_active', False))
            counts['mass_witness_broke_win'] += int(e.get('broken', 0) > 0)
    return dict(counts)
