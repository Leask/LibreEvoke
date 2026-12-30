"""Exact finite replay of alternative source signs, not held-out tuning."""

import numpy as np

from l1_encode import check
from l1202_crosscodes import unpack
from l1211_separate import evidence
from l1226_queryfield import representation
from l1229_contrastmap import GRID, assign_one, normalize

DRAWS = 127
SEED = 123201
METRICS = ('wins', 'net', 'private')


def signs(raw, target):
    """All signs are relative to the existing human orientation."""
    diff = raw[:, 0] - raw[:, 1]
    native = np.where(diff >= 0., 1, -1) * target.astype(np.int64)
    opposed = raw[:, 0] * raw[:, 1] < 0.
    bins = np.empty(len(diff), dtype=np.int64)
    for b in (0, 1):
        idx = np.flatnonzero(opposed == b)
        if len(idx):
            order = idx[np.argsort(abs(diff[idx]), kind='stable')]
            bins[order] = b * 4 + 4 * np.arange(len(idx)) // len(idx)
    flags = np.ones((DRAWS + 2, len(diff)), dtype=np.int64)
    flags[1] = native
    rng = np.random.default_rng(SEED)
    for row in flags[2:]:
        for k in np.unique(bins):
            idx = bins == k
            row[idx] = native[idx] * rng.permutation(native[idx])
    for k in np.unique(bins):
        idx = bins == k
        check(np.all((flags[2:, idx] != native[idx]).sum(1) == (native[idx] < 0).sum()), 'Count')
    return flags, bins


def operator(source, target, inv, shift):
    w, _, _, gap = evidence(source)
    raw = (w * gap).sum(1).reshape(-1, 2)
    flags, bins = signs(raw, source['target'])
    q = representation(source['qi'], w, 'full')
    x = normalize(q[::2] - q[1::2])
    doc = unpack(source['di'], source['dw'])
    y = normalize((doc[::10] - doc[1::10]).multiply(source['target'][:, None]).tocsr())
    lhs = (x @ x.T).toarray() + np.eye(x.shape[0])
    check(np.allclose(lhs @ inv, np.eye(len(inv)), atol=1.e-11), 'Operator')
    check(np.array_equal(shift, q.mean(0).A1), 'Center')
    inp = representation(target['qi'], target['qw'].astype(float), 'full')
    kernel = (inp @ x.T).toarray() - x @ shift
    coeff = np.einsum('ij,jk->ik', kernel, inv)
    return flags, bins, coeff, y.tocsc(), int((raw[:, 0] == raw[:, 1]).sum())


def totals(m):
    # Episode, variant, query side, main plus two private comparisons.
    pair = m[:, :, :, 0]
    wins = (pair > 0.).all(2).sum(0)
    bad = (pair < 0.).all(2).sum(0)
    private = (m[:, :, :, 1:] > 0.).sum((0, 2, 3))
    return np.stack([wins, wins - bad, private], axis=1)


def summarize(values):
    result = {}
    for name, v in zip(METRICS, values.T, strict=True):
        null = v[2:]
        q95 = int(np.sort(null)[(95 * len(null) - 1) // 100])
        result[name] = dict(human=int(v[0]), native=int(v[1]), mean=float(null.mean()),
                            q95=q95, tail=int((null >= v[0]).sum()))
    passed = all(result[k]['human'] > max(result[k]['native'], result[k]['q95']) for k in METRICS[:2])
    return result, passed and bool(values[0, 2] >= values[1, 2])


def responses(prior, w, matrix, expected):
    """Collapse duplicate priorities only within this query."""
    unique, idx = np.unique(matrix, axis=0, return_inverse=True)
    steps = np.stack([assign_one(prior, row, w, False) for row in unique])
    check(np.array_equal(steps[idx[0]], expected), 'Human replay')
    same = (np.sort(steps) == np.sort(prior)).all(1)
    reverse = (np.sort(steps) == np.sort(-prior)).all(1)
    check((same | reverse).all() and np.array_equal(w + steps, (w + steps).astype('e')), 'Movement')
    return steps[idx]


def evaluate(source, target, prior, fitted):
    args = source, target, fitted['inv'], fitted['shift']
    flags, bins, coeff, y, ties = operator(*args)
    w, ids, private, h = evidence(target)
    sign = np.column_stack([target['target'], -target['target']]).ravel()
    ref, expect = fitted['priority_full'], fitted['step_full']
    native, margins = [], []
    for i in range(len(ids)):
        value = y[:, ids[i]].T @ (coeff[i] * flags).T
        priority = np.rint(value.T * GRID) / GRID
        check(np.array_equal(priority[0], ref[i]), 'Priority')
        moves = responses(prior[i], w[i], priority, expect[i])
        after = w[i] + moves
        main = (after * h[i]).sum(1) * sign[i]
        own = (after[:, None, :] * private[i]).sum(2) * target['labels'][i]
        native.append(moves[1])
        margins.append(np.column_stack([main, own]))
    m = np.stack(margins).reshape(-1, 2, len(flags), 3).transpose(0, 2, 1, 3).copy()
    check(np.array_equal(m[:, 0, :, 0].ravel(), fitted['margin_full'][:len(ids)]), 'Actual')
    scores, passed = summarize(totals(m))
    result = dict(scores=scores, passed=passed, corrections=int((flags[1] < 0).sum()), ties=ties)
    return result, dict(margins=m, native=np.stack(native).reshape(-1, 2, 64), flags=flags, bins=bins)
