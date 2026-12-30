"""Offline local priority counterfactuals. No runner or data discovery."""

from hashlib import sha256

import numpy as np

from l3_train_audit import accuracy, require
from l3_train_policy import SEEDS, STEPS, apply_query, direction, evaluate, fit_direction
from l3_train_shells import fixed


BUDGET = 1 / 8
EPS = 1e-10


def moves(w, scores):
    """Original priorities followed by swaps of each unordered pair of atoms."""
    require(w.ndim == 1 and scores.shape == w.shape)
    require(np.isfinite(scores).all() and np.ptp(scores) > 0)
    require(np.isfinite(w).all() and (w > 0).all())
    k = len(w)
    lo, hi = np.triu_indices(k, k=1)
    rank = np.argsort(np.argsort(scores, kind='stable'))
    orders = np.tile(rank, (1 + len(lo), 1))
    rows = np.arange(1, len(orders))
    orders[rows, lo], orders[rows, hi] = rank[hi], rank[lo]
    p = w / w.sum()
    change = direction(np.broadcast_to(p, orders.shape), orders) * BUDGET
    require(np.all(abs(change.sum(1)) < 1e-12) and np.all(p + change > 0))
    require(np.all(abs(abs(change).sum(1) - 2 * BUDGET) < 1e-12))
    return change * w.sum()


def classify(frozen, outcomes):
    """A positive net alone is insufficient: require componentwise dominance."""
    student = outcomes[0]
    delta = outcomes[1:] - student
    net = delta.sum(1)
    safe = np.all(delta >= 0, axis=1) & (net > 0)
    rescued = np.any((delta > 0) & (student < frozen), axis=1)
    return dict(
        safe=int(np.any(safe)),
        student_damage=int(np.any(student < frozen)),
        damage_rescue=int(np.any(safe & rescued)),
        any_net=int(np.any(net > 0)),
        profitable_unsafe=int(np.any((net > 0) & ~safe)),
        safe_swaps=int(safe.sum()),
        gains=int((net > 0).sum()),
        losses=int((net < 0).sum()),
        best_safe=float(net[safe].max(initial=0)),
        best_net=float(net.max(initial=0)),
        uniform=float(net.mean()),
    )


def audit_one(w, scores, diff, gap):
    require(diff.shape == (len(gap), len(w)))
    changes = moves(w, scores)
    margins = gap + np.einsum('ck,nk->nc', diff, changes)
    require(np.isfinite(margins).all())
    outcomes = accuracy(margins)
    frozen = accuracy(gap)
    result = classify(frozen, outcomes)
    # Only an identically zero contrast with a zero offset is a structural tie.
    structural = (gap == 0) & (diff == 0).all(axis=1)
    close = (abs(margins) < EPS).any(axis=0) | (abs(gap) < EPS)
    distance = np.max(abs(changes[1:] - changes[0]), axis=1)
    result.update(
        uncertain=int(np.any(close & ~structural)),
        near_nonzero=int(((abs(margins) < EPS) & (margins != 0)).sum()),
        inert=int((distance <= 1e-12 * w.sum()).sum()),
    )
    return result, np.stack([frozen, outcomes[0]])


def replay(data, seed):
    """Refit only the old direction. No query labels enter its own scoring."""
    folds = np.split(np.random.default_rng(seed).permutation(len(data.w)), 4)
    scores = np.empty_like(data.w)
    gaps = np.empty(data.gap.shape[:2])
    wins = np.empty((len(data.w), 2, 8))
    scales = []
    for i, ids in enumerate(folds):
        train = np.concatenate([fold for j, fold in enumerate(folds) if i != j])
        matrix, alpha = fit_direction(data, train)
        scales.append(float(alpha))
        scores[ids] = apply_query(data, ids, matrix)[1]
        gaps[ids] = data.gap[ids] @ [1., alpha]
        wins[ids] = evaluate(data, ids, scores[ids], alpha, np.array([0., BUDGET]))
    return scores, gaps, wins, scales, folds[0][:8]


def inspect_rows(data, replayed, ids):
    scores, gaps, wins = replayed[:3]
    rows = []
    for i in ids:
        row, check = audit_one(data.w[i], scores[i], data.diff[i], gaps[i])
        require(np.array_equal(check, wins[i]))
        rows.append(row)
    return rows


def combine(parts):
    safe = np.array([[row['safe'] for row in group] for group in parts], dtype=bool)
    totals = [
        {key: sum(row[key] for row in group) for key in group[0]}
        for group in parts
    ]
    shared = int(np.all(safe, axis=0).sum())
    excess = sum(x['best_safe'] - x['uniform'] for x in totals)
    enough = safe.sum(1).min() >= 16 and shared >= 8 and excess > 0
    stable = not any(x['uncertain'] for x in totals)
    return dict(
        totals=totals,
        shared=shared,
        excess=excess,
        decision='review_boundary' if not stable else ('test' if enough else 'stop'),
    )


def study(data, reference):
    """Caller supplies the pinned TRAIN slate and verified L3.2 reference."""
    require(data.w.shape == (256, 64) and BUDGET == STEPS[2])
    counts, net = fixed(reference)
    expected = counts[2]
    observed = np.zeros_like(expected)
    prepared = []
    for j, seed in enumerate(SEEDS):
        item = replay(data, seed)
        _, _, wins, scales, _ = item
        previous = reference['partitions'][j]
        require(seed == previous['seed'] and scales == previous['scales'])
        base = wins[:, 0].reshape(256, 2, 4).mean((0, 2))
        require(np.array_equal(base, previous['frozen']))
        change = (wins[:, 1] - wins[:, 0]).reshape(256, 2, 4)
        require(change.sum() == net[2, j])
        observed += np.stack([np.maximum(sign * change, 0).sum((0, 2)) for sign in (1, -1)])
        prepared.append(item)
    require(np.array_equal(observed, expected))
    pilot = prepared[0][4]
    subset = inspect_rows(data, prepared[0], pilot)
    parts = [inspect_rows(data, item, range(256)) for item in prepared]
    require(subset == [parts[0][i] for i in pilot])
    digest = sha256()
    for scores, gaps, wins, _, _ in prepared:
        for array in (scores, gaps, wins):
            digest.update(array.tobytes())
    return dict(
        fixed=observed.tolist(), replay_sha256=digest.hexdigest(),
        seeds=list(SEEDS), pilot=len(pilot), swaps_per_query=2016, **combine(parts),
    )
