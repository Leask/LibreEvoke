"""Episode-level supervision at a fixed allocation budget."""

from itertools import product

import numpy as np

from l1_encode import check
from l1211_separate import evidence
from l1216_companions import basis, companions, transfer
from l1220_pairnoise import grid


def directions():
    rows = [r for r in product((-1, 0, 1), repeat=3) if next((v for v in r if v), 0) == 1]
    u = np.array(rows, dtype=float)
    return u / np.linalg.norm(u, axis=1, keepdims=True)


def votes(margin):
    """Inputs: episode, axis, tie order, orientation, side."""
    check(margin.shape[2:] == (2, 2, 2), 'Axes')
    win = (margin > 0.).all(-1).astype(int)
    net = win - (margin < 0.).all(-1)
    return dict(win=win, net=net)


def contrast(values):
    return values[..., 0] - values[..., 1]


def stable(delta):
    s = np.sign(delta)
    return np.where(s[..., 0] == s[..., 1], s[..., 0], 0)


def describe(values, proxies):
    delta = contrast(values)
    vote = stable(delta)
    counts = (vote != 0).sum(1)
    effective = float(counts.sum() ** 2 / (counts @ counts)) if counts.any() else 0.
    primary = values[:, :, 0, :]
    out = dict(vary=int((np.ptp(primary, axis=(1, 2)) > 0).sum()),
               raw=int((delta[:, :, 0] != 0).sum()),
               unstable=int((np.sign(delta[:, :, 0]) != np.sign(delta[:, :, 1])).sum()),
               exposed=int((counts > 0).sum()), total=int(counts.sum()), effective=effective,
               sufficient=bool(effective >= 32 and (counts > 0).sum() >= 32))
    agreement = {}
    for k, x in proxies.items():
        match = vote * np.sign(x)
        agreement[k] = dict(same=int((match > 0).sum()), opposite=int((match < 0).sum()),
                            tied=int(((match == 0) & (vote != 0)).sum()))
    return dict(**out, agreement=agreement)


def inventory(data, bank):
    w, ids, _, gap = evidence(data)
    n = len(data['target'])
    check(np.array_equal(bank[:len(ids)], ids), 'Bank prefix')
    raw = companions(bank, bank, True)[:len(ids)]
    phi = basis(w, raw)['full']
    move = grid(ids, w, phi)
    signs = np.column_stack([data['target'], -data['target']]).reshape(-1, 1)
    h = gap * signs
    baseline = (w * h).sum(1).reshape(n, 2)
    margins, slopes, steps = [], [], []
    budget = None
    for u in directions():
        a, b = move(u), move(-u)
        for v, step in ((u, a), (-u, b)):
            for i in range(min(4, len(ids))):
                check(np.array_equal(transfer(ids[i], w[i], phi[i] @ v)[0], step[i]), 'Allocator')
        for step in (a, b, -a, -b):
            if budget is None:
                budget = abs(step).sum(1)
            check(np.array_equal(abs(step).sum(1), budget), 'Budget')
            check((abs(step) <= .25 * w).all() and np.array_equal(w + step, (w + step).astype('e')), 'FP16')
        steps.append(np.stack([a, b], axis=1).reshape(n, 2, 2, 64))
        m = [((w + step) * h).sum(1).reshape(n, 2) for step in (a, b, -b, -a)]
        margins.append(np.stack(m, axis=1).reshape(n, 2, 2, 2))
        slopes.append((w * h * (phi @ u)).sum(1).reshape(n, 2).sum(1))
    margin = np.stack(margins, axis=1)
    slope = np.stack(slopes, axis=1)
    actions = np.stack(steps, axis=1).astype('f')
    primary = margin[:, :, 0]
    proxy = dict(slope=slope, total=contrast(primary.sum(-1)), weak=contrast(primary.min(-1)))
    result = {k: describe(v, proxy) for k, v in votes(margin).items()}
    result.update(n=n, identity=int((baseline > 0.).all(1).sum()),
                  different=int((actions[:, :, :, 0] != -actions[:, :, :, 1]).any(-1).sum()))
    return result, dict(margin=margin, slope=slope, actions=actions, baseline=baseline)
