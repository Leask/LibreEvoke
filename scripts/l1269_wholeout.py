"""Measure cross-query generalization with block ridge deletion."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from l1_encode import check
from l1220_pairnoise import grid
from l1251_farvote import screen
from l1268_coordfit import SLOTS, blocks, design, hybrid, rank

ARMS = ('whole', 'seen', 'foreign', 'native', 'teacher', 'raw', 'reflect', 'base', 'reverse')
FIELDS = ('pair', 'head', 'word_pair', 'word_head', 'gram_pair', 'gram_head', 'value')


def solve(ids, w, bank, y):
    width = bank.shape[1]
    shape = (len(ids), 64, 2)
    check(y.shape == shape and len(ids) >= 2, 'Two responses')
    normal = np.zeros((width, width))
    rhs = np.zeros((width, 2))
    for ix, v, u in blocks(ids, w, bank):
        x = design(v, u, 'coord').reshape(-1, width)
        normal += x.T @ x
        rhs += x.T @ y[ix].reshape(-1, 2)
    ridge = normal.trace() / width
    check(ridge > 0., 'Zero geometry')
    a = normal + ridge * np.eye(width)
    factor = cho_factor(a)
    param = cho_solve(factor, rhs)
    whole, seen = np.empty(shape), np.empty(shape)
    leverage = np.empty(len(ids))
    for ix, v, u in blocks(ids, w, bank):
        x = design(v, u, 'coord')
        seen[ix] = x @ param
        ax = cho_solve(factor, x.reshape(-1, width).T).T.reshape(x.shape)
        k = x @ ax.transpose(0, 2, 1)
        leverage[ix] = k.trace(axis1=1, axis2=2)
        # Delete the entire response block, not one scalar residual.
        whole[ix] = y[ix] - np.linalg.solve(np.eye(64) - k, y[ix] - seen[ix])
        for i in (0, len(ids) // 2, len(ids) - 1):
            if ix.start <= i < ix.stop:
                b = x[i - ix.start]
                refit = np.linalg.solve(a - b.T @ b, rhs - b.T @ y[i])
                check(np.allclose(whole[i], b @ refit, rtol=0., atol=1.e-11), 'Direct refit')
    check(np.isfinite(whole).all(), 'Nonfinite')
    return dict(param=param, whole=whole, seen=seen, leverage=leverage, ridge=ridge)


def evaluate(rows, y, state, foreign, mixture):
    w, ids = rows['qw'].astype(float), rows['qi']
    out = np.stack([state['whole'][:, :, 0], state['seen'][:, :, 0], foreign,
                    state['whole'][:, :, 1], y[:, :, 0]], axis=1)
    steps = [grid(ids, w, f[:, :, None])(np.ones(1)) for f in np.rint(out * 2 ** 32).transpose(1, 0, 2)]
    raw = grid(ids, w, w[:, :, None])(np.ones(1))
    steps.extend([raw, -raw, np.zeros_like(raw), -steps[0]])
    for j, delta in enumerate(steps):
        after = w + delta
        check((after > 0.).all() and np.array_equal(after, after.astype('e')), 'FP16')
        check((abs(delta) <= w * .25).all() and not delta.sum(1).any(), 'Limits')
        if j != 7:
            check(np.array_equal(abs(delta).sum(1), abs(raw).sum(1)), 'Budget')
    # Preserve the exact nine-arm slots of L1.268 for reference replay.
    pure, values, steps = rank(rows, dict(zip(SLOTS, steps, strict=True)))
    diff = hybrid(rows, steps, mixture)
    effect = diff.mean(0).transpose(1, 0, 2).reshape(len(ARMS), 4)
    credit = np.einsum('qki,qi->k', steps, y[:, :, 0])
    check(credit[4] > 0., 'No direct gain')
    learned = {}
    for j, (slot, key) in enumerate(zip(SLOTS, ARMS, strict=True)):
        learned[key] = dict(**pure[slot], value=float(credit[j] / credit[4]))
        learned[key].update(dict(zip(FIELDS[2:6], effect[j].tolist(), strict=True)))
    loss = ((out - out[:, 4:5]) ** 2).sum((0, 2)) / np.square(out[:, 4]).sum()
    tests = [screen(cell[:, :1] - cell[:, [7, 3, 5]]) for cell in diff.transpose(1, 0, 2, 3)]
    gate = {k: bool((effect[j] > 1.e-12).all()) for j, k in enumerate(ARMS[:5])}
    gate['pure'] = all(learned['whole'][k] >= learned['base'][k] for k in FIELDS[:2])
    gate['screen'] = all(t['passed'] for t in tests)
    info = dict(learned=learned, gate=gate, tests=tests, loss=loss.tolist(), freedom=float(state['leverage'].sum()))
    return info, dict(**state, signals=out, steps=steps, values=values, diff=diff)
