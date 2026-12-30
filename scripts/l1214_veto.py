"""Certified integer transfer bounds with local preference constraints."""

from itertools import product

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

from l1_encode import check
from l1211_separate import evidence
from l1212_reachgrid import counts

SIGNS = tuple(product((1, -1), repeat=2))
WIDTH = 64
ROWS = 2 * WIDTH + 1
PROOF = 4 * ROWS


def solve(difference, allowed, capacity, budget):
    """Minimize the negative improvement, then check the integer dual."""
    n = len(capacity)
    gain = difference[None, :] - difference[:, None]
    i, j = np.where(allowed & (gain > 0))
    m = len(i)
    proof = np.zeros(4 * (2 * n + 1), dtype=np.int64)
    if not m:
        return 0, proof
    row = np.concatenate([i, n + j, np.full(m, 2 * n)])
    incidence = csc_matrix((np.ones(3 * m), (row, np.tile(np.arange(m), 3))),
                           shape=(2 * n + 1, m))
    bound = np.append(np.tile(capacity, 2), budget)
    costs = gain[i, j]
    res = linprog(-costs, A_ub=incidence, b_ub=bound, method='highs-ds')
    check(res.success, 'Solver')
    x = np.rint(res.x).astype(np.int64)
    price = np.rint(-res.ineqlin.marginals).astype(np.int64)
    used = np.zeros_like(bound)
    np.add.at(used, row, np.tile(x, 3))
    check((x >= 0).all() and (used <= bound).all(), 'Primal')
    check((price >= 0).all() and (price[i] + price[n + j] + price[-1] >= costs).all(), 'Dual')
    check(int(x @ costs) == int(price @ bound), 'Gap')
    nz = x > 0
    check(nz.sum() <= len(price), 'Not basic')
    proof[:len(price)] = price
    edges = proof[len(price):].reshape(-1, 3)
    edges[:nz.sum()] = np.column_stack([i[nz], j[nz], x[nz]])
    return int(x @ costs), proof


def masks(source):
    delta = source[:, None, :] - source[:, :, None]
    result = [(delta != 0.).any(0)]
    for sign in SIGNS:
        change = delta * np.array(sign)[:, None, None]
        any_gain = (change > 0.).any(0)
        result.extend([any_gain, any_gain & (change >= 0.).all(0)])
    return result


def achieved(w, source, h, step):
    unit = 2. ** max(-24, int(np.frexp(w.max())[1]) - 11)
    cap = np.floor(np.minimum(.25 * w, np.exp2(np.frexp(w)[1]) - w) / unit).astype(np.int64)
    cost = abs(step.astype(float)).sum()
    budget = int(cost / (2 * unit))
    check(2 * budget * unit == cost and budget > 0, 'Budget')
    difference = (h * 2. ** 24).astype(np.int64)
    check(np.array_equal(difference, h * 2. ** 24), 'Integers')
    check(int(abs(difference).max()) * int(cap.sum()) * 8 < 2 ** 62, 'Range')
    result = [solve(difference, edge, cap, budget) for edge in masks(source)]
    values, proof = zip(*result, strict=True)
    return np.array(values) * (unit * 2. ** -24), np.stack(proof)


def summary(base, grid, positive, values):
    original = base.reshape(-1, 2)
    gains = values[:, 1::2]
    safe = values[:, 2::2]
    check((safe >= base[:, None]).all() and (safe <= gains).all(), 'Nested')
    check((gains <= values[:, :1]).all() and (values[:, 0] <= grid).all(), 'Grid')
    arms = dict(grid=grid, distinct=values[:, 0], positive=positive)
    stats = {k: counts(original, x.reshape(-1, 2)) for k, x in arms.items()}
    for k, mat in [('any', gains), ('veto', safe)]:
        stats[k] = counts(original, mat[:, 0].reshape(-1, 2))
        chance = (mat > 0.).mean(1)
        stats[k]['null_side'] = float(chance.sum() - (base > 0.).sum())
        prob = chance.reshape(-1, 2).prod(1)
        stats[k]['null_joint'] = float(prob.sum() - (original > 0.).all(1).sum())
    v = stats['veto']
    passed = v['joint'][1] > max(stats['positive']['joint'][1], v['null_joint'])
    return dict(n=len(original), counts=stats, passed=passed)


def evaluate(data, fan):
    w, _, source, h = evidence(data)
    y = data['target']
    h *= np.column_stack([y, -y]).reshape(-1, 1)
    base = (w * h).sum(1)
    check(np.array_equal(base, fan[:, 0]), 'Original')
    grid = fan[:, 1]
    positive = np.maximum(fan[:, 4], fan[:, 8])
    values = np.repeat(base[:, None], 9, axis=1)
    rows = np.flatnonzero((base <= 0.) & (grid > 0.))
    proofs = np.zeros((len(rows), 9, PROOF), dtype=np.int64)
    for i, q in enumerate(rows):
        signed = source[q] * data['labels'][q, :, None]
        gain, proofs[i] = achieved(w[q], signed, h[q], data['step'][q, 0])
        values[q] += gain
    stats = summary(base, grid, positive, values)
    return stats, dict(rows=rows, proofs=proofs, values=values)
