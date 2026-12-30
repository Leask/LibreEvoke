"""Isolate self exposure by replacing one whole TRAIN episode."""

import numpy as np
from scipy.linalg import solve

from l1_encode import check
from l1202_crosscodes import unpack
from l1211_separate import evidence
from l1216_companions import score, transfer
from l1226_queryfield import representation
from l1229_contrastmap import GRID, assign_one, normalize

SIZE = 313
ROLES = ('inside', 'outside', 'across')
ARMS = (*ROLES, *(k + '_native' for k in ROLES), 'reflected', 'raw', 'base')
FIELDS = ('wins', 'net', 'private', 'repairs', 'loss')


def window(i, n, role, size=SIZE):
    check(n > size > 0 and role in ROLES, 'Window')
    rows = (i + np.arange(1, size + 1, dtype=np.int64)) % n
    if role != 'across':
        check(0 <= i < n and i not in rows, 'Home exclusion')
        if role == 'inside':
            rows[-1] = i
    check(len(np.unique(rows)) == size, 'Repeated source')
    return rows


def query_codes(data):
    return representation(data['qi'], data['qw'].astype(float), 'full')


def bank(data, inputs):
    q = query_codes(data)
    x = normalize(q[::2] - q[1::2])
    doc = unpack(data['di'], data['dw'])
    target = data['target']
    y = normalize((doc[::10] - doc[1::10]).multiply(target[:, None]).tocsr())
    w, _, _, h = evidence(data)
    gap = (w * h).sum(1).reshape(-1, 2)
    native = np.where(gap[:, 0] >= gap[:, 1], 1, -1) * target
    lhs = (x @ x.T).toarray() + np.eye(len(target))
    center = ((q[::2] + q[1::2]) @ x.T).toarray() / 2.
    return lhs, center, (inputs @ x.T).toarray(), y.tocsc(), native


def solve_map(lhs, center, kernel, rows):
    """A query's dual coefficients without constructing the full map."""
    gram = lhs[np.ix_(rows, rows)]
    rhs = kernel[:, rows] - center[np.ix_(rows, rows)].mean(0)
    coef = solve(gram, rhs.T, assume_a='pos')
    check(np.max(abs(gram @ coef - rhs.T)) < 1.e-10, 'Solve residual')
    return coef.T


def replay(i, role, params, ids, w, raw):
    lhs, center, kernel, y, native = params
    rows = window(i, len(native), role)
    coef = solve_map(lhs, center, kernel[2 * i:2 * i + 2], rows)
    if i == 0:
        for a in range(2):
            one = solve_map(lhs, center, kernel[a:a + 1], rows)
            check(np.allclose(one[0], coef[a], atol=1.e-12, rtol=0.), 'Single query')
    labels = {role: np.ones(SIZE), role + '_native': native[rows]}
    if role == 'inside':
        labels['reflected'] = np.ones(SIZE)
        labels['reflected'][-1] = -1.
    steps = {k: [] for k in labels}
    for j in range(2):
        p = 2 * i + j
        basis = y[:, ids[p]].toarray()[rows]
        for k, sign in labels.items():
            slope = (coef[j] * sign) @ basis
            priority = np.rint(slope * GRID) / GRID
            steps[k].append(assign_one(raw[p], priority, w[p], False))
    return rows, coef, steps


def decision(scores):
    flags = {}
    for k in ROLES:
        ref = (k + '_native', 'reflected') if k == 'inside' else (k + '_native',)
        improved = all(scores[k][j] > scores[t][j] for j in ('wins', 'net') for t in ref)
        ranking = all(scores[k][j] > scores[t][j] for j in ('wins', 'net') for t in ('base', 'raw'))
        retained = scores[k]['private'] >= scores['base']['private']
        flags[k] = dict(direction=improved, ranking=ranking, retained=retained)
    return flags


def evaluate(home, other, target):
    inputs = query_codes(target)
    banks = bank(home, inputs), bank(other, inputs)
    ids, w = target['qi'], target['qw'].astype(float)
    raw = np.stack([transfer(j, v, v)[0] for j, v in zip(ids, w, strict=True)])
    outputs = {k: [] for k in ARMS if k not in ('base', 'raw')}
    stored = {}
    for role in ROLES:
        rows, coeff = [], []
        for i in range(len(w) // 2):
            index, coef, actions = replay(i, role, banks[int(role == 'across')], ids, w, raw)
            rows.append(index)
            coeff.append(coef)
            for k, values in actions.items():
                outputs[k].extend(values)
        stored['rows_' + role] = np.stack(rows)
        stored['coef_' + role] = np.stack(coeff)
    steps = {k: np.stack(v) for k, v in outputs.items()}
    for change in steps.values():
        check(np.array_equal(w + change, (w + change).astype('e')) and (w + change > 0.).all(), 'FP16')
        same = (np.sort(change) == np.sort(raw)).all(1)
        reverse = (np.sort(change) == np.sort(-raw)).all(1)
        check((same | reverse).all(), 'Budget')
    steps.update(raw=raw, base=np.zeros_like(w))
    scores, arrays = score(target, steps)
    for k, arr in arrays.items():
        stored[k] = arr.reshape(len(w) // 2, 2, -1)
    return dict(learned=scores, gate=decision(scores)), stored
