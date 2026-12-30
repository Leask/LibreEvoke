"""Directional measure of feasible finite allocations, not a policy search."""

import numpy as np

from l1_encode import check
from l1211_separate import evidence
from l1216_companions import score
from l1220_pairnoise import grid
from l1276_jointfloor import basis, encode

ARMS = ('sphere', 'plane', 'normal')
FIELDS = ('loose', 'protected', 'strong', 'both', 'retained')
SEEDS = (128101, 128102)
COUNT = 512
CHUNK = 16
MINIMUM = 8


def directions(params, count, site, seed):
    endpoints = params[:, [4, 1]]
    q, r = np.linalg.qr(endpoints)
    check(abs(np.diag(r)).min() > 1.e-10, 'Degenerate plane')
    u = np.random.default_rng([seed, site]).normal(size=(count, 6))
    plane = np.einsum('ij,kj->ki', q, np.einsum('ij,ki->kj', q, u))
    x = np.stack([u, plane, u - plane])
    norm = np.linalg.norm(x, axis=2, keepdims=True)
    check(norm.min() > 1.e-10, 'Zero length')
    return x / norm


def record(after, diff):
    """Integer ternary state per side and two private wins (9 states)."""
    sign = np.sign((after * diff[:, 0]).sum(-1)).astype(np.int8)
    priv = sum(((after * diff[:, j]).sum(-1) > 0.).astype(np.int8) for j in (1, 2))
    return (sign + 1 + 3 * priv).astype(np.int8)


def decode(state):
    s = (state % 3 - 1).reshape(*state.shape[:-1], -1, 2)
    wins = np.all(s > 0, axis=-1).astype(np.int16)
    loss = np.all(s < 0, axis=-1).astype(np.int16)
    private = (state // 3).reshape(s.shape).sum(-1)
    return np.stack([wins, wins - loss, private], axis=-1)


def sample(ids, w, x, axes, diff, mass):
    blocks = []
    for start in range(0, len(axes), CHUNK):
        beta = axes[start:start + CHUNK]
        level = np.rint(np.einsum('qij,kj->kqi', x, beta) * 2 ** 32)
        check((np.ptp(level, axis=2) > 0.).all(), 'Flat sample')
        delta = np.stack([grid(ids, w, z[:, :, None])(np.ones(1)) for z in level])
        check(not delta.sum(2).any() and (abs(delta).sum(2) == mass).all(), 'Budget')
        check((abs(delta) <= .25 * w).all(), 'Capacity')
        sides = []
        for sign in (1., -1.):
            after = w + sign * delta
            check((after > 0.).all() and np.array_equal(after, after.astype('e')), 'FP16')
            sides.append(record(after, diff))
        blocks.append(np.stack(sides, axis=1))
    return np.concatenate(blocks)


def thresholds(controls):
    loose = controls['base'][:2]
    strong = np.maximum.reduce([stats[:2] for stats in controls.values()])
    floor = max(controls['base'][2], controls['raw'][2])
    return loose, strong, floor


def screen(counts, controls):
    loose, strong, floor = thresholds(controls)
    metrics = counts[:, :, :2]
    gain = (metrics > loose).all(2)
    retain = counts[:, :, 2] >= floor
    protect = gain & retain
    clear = retain & (metrics > strong).all(2) & (metrics > metrics[:, ::-1]).all(2)
    return np.column_stack([gain.any(1), protect.any(1), clear.any(1), protect.all(1), retain.any(1)])


def summarize(state, controls):
    # Shape: two banks, directions, opposite signs, query sides.
    by_group = decode(state)
    totals = by_group.sum(-2)
    flags = [screen(x, controls) for x in totals]
    per_bank = [dict(zip(FIELDS, f.sum(0).tolist(), strict=True)) for f in flags]
    combined = {k: sum(x[k] for x in per_bank) for k in FIELDS}
    retained = totals[totals[:, :, :, 2] >= thresholds(controls)[2]]
    info = dict(banks=per_bank, protected_front=retained.max(0).tolist() if len(retained) else None,
                separate=by_group.max((0, 1, 2)).sum(0).tolist(), maximum=totals.max((0, 1, 2)).tolist())
    return combined, info


def run_site(rows, bank, params, count, site):
    w, ids, priv, d = evidence(rows)
    signs = np.column_stack([rows['target'], -rows['target']]).reshape(-1, 1)
    diff = np.concatenate([(signs * d)[:, None], rows['labels'][:, :, None] * priv], axis=1)
    steps, _ = encode(ids, w, bank, params)
    stats, _ = score(rows, {k: steps[k] for k in ('bands', 'duals', 'raw', 'reflect', 'base')})
    controls = {k: [v['wins'], v['net'], v['private']] for k, v in stats.items()}
    mass = abs(steps['raw']).sum(1)
    for name, value in controls.items():
        check(decode(record(w + steps[name], diff)).sum(0).tolist() == value, 'Control replay')
    x = basis(ids, w, bank)
    axes = np.stack([directions(params, count, site, seed) for seed in SEEDS])
    arrays = dict(axes=axes)
    tables, learned = {}, {}
    for j, arm in enumerate(ARMS):
        arrays[arm] = np.stack([sample(ids, w, x, b[j], diff, mass) for b in axes])
        learned[arm], tables[arm] = summarize(arrays[arm], controls)
    enough = all(b['strong'] >= MINIMUM for b in tables['sphere']['banks'])
    return dict(controls=controls, tables=tables, learned=learned, enough=enough), arrays
