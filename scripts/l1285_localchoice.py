"""Choose the sign of a fixed move from two other product contrasts."""

import numpy as np

from l1_encode import check
from l1211_separate import evidence
from l1220_pairnoise import grid
from l1276_jointfloor import basis
from l1281_solidangle import record

ARMS = ('human', 'native', 'discrete', 'reverse', 'fair', 'unchanged', 'oracle')
FIELDS = ('wins', 'net', 'private')
SEED = 128501
REPS = 4096
EPS = 1.e-12


def utility(delta, priv, human, original):
    centered = priv - priv.mean(-1, keepdims=True)
    length = np.linalg.norm(centered, axis=-1, keepdims=True)
    normalized = centered / np.where(length > 0., length, 1.)
    response = np.einsum('kqi,qji->kqj', delta, normalized)
    out = []
    for sign in (human, original):
        gain = (response * sign).sum(-1)
        out.append(np.where(abs(gain) <= EPS, 0, np.sign(gain)))
    return np.stack(out, axis=-1).astype(np.int8)


def decisions(state, signs):
    pos, neg = state[:, 0], state[:, 1]
    discrete = np.sign(pos // 3 - neg // 3)
    oracle = np.sign(pos % 3 - neg % 3)
    human, original = signs[:, :, 0], signs[:, :, 1]
    on = (pos % 3 == 2) != (neg % 3 == 2)

    def unique(x):
        return int(np.any(x, axis=0).sum())

    stats = dict(flips=unique(on), grade=unique(on & (discrete != 0)),
                 response=unique(on & (human != 0)),
                 differ=unique(on & (human != original)),
                 events=int(on.sum()), disagreement=int((on & (human != original)).sum()),
                 margin_only=int((on & (human != 0) & (discrete == 0)).sum()))
    return dict(human=human, native=original, discrete=discrete, reverse=-human,
                fair=np.zeros_like(human), oracle=oracle), stats


def expected(state, sign):
    prob = (sign.astype(float) + 1.) / 2.

    def average(x):
        return (prob * x[:, 0] + (1. - prob) * x[:, 1]).mean(0).reshape(-1, 2)

    wins = average(state % 3 == 2).prod(-1)
    loss = average(state % 3 == 0).prod(-1)
    return np.column_stack([wins, wins - loss, average(state // 3).sum(-1)])


def table(state, signs, base):
    options, report = decisions(state, signs)
    values = {k: expected(state, sign) for k, sign in options.items()}
    values['unchanged'] = expected(np.stack([base, base])[None], np.zeros_like(base)[None])
    ordered = np.stack([values[k] for k in ARMS], axis=1)
    totals = ordered.sum(0)
    check((totals[-1, :2] >= totals[:-2, :2]).all(), 'Choice ceiling')
    report.update(totals=totals.tolist(), passed=bool((totals[0, :2] > totals[1:-1, :2]).all()))
    return ordered, report


def resample(values, idx, reps):
    n = values.shape[1]
    draws = np.random.default_rng(SEED + idx).multinomial(n, np.full(n, 1. / n), size=reps)
    avg = values.mean(0)
    gap = (avg[:, :1, :2] - avg[:, [1, 4], :2]).reshape(n, 4)
    lower = np.quantile(draws @ gap, .05, axis=0, method='inverted_cdf')
    return draws.astype(np.int32), lower


def run_site(rows, bank, axes, frozen, idx, reps):
    w, ids, priv, d = evidence(rows)
    y = rows['target']
    orient = np.column_stack([y, -y]).reshape(-1, 1)
    human = rows['labels']
    original = np.sign((w[:, None] * priv).sum(-1))
    diff = np.concatenate([(orient * d)[:, None], human[:, :, None] * priv], axis=1)
    base = record(w, diff)
    x = basis(ids, w, bank)
    signals, values, batches = [], [], []
    for b, directions in enumerate(axes):
        choices = []
        for j, beta in enumerate(directions):
            p = np.rint(np.einsum('qij,j->qi', x, beta) * 2 ** 32)
            delta = grid(ids, w, p[:, :, None])(np.ones(1))
            for k, side in enumerate((w + delta, w - delta)):
                check(np.array_equal(record(side, diff), frozen[b, j, k]), 'Frozen states')
                check((side > 0.).all() and np.array_equal(side, side.astype('e')), 'Grid')
            check((abs(delta) <= .25 * w).all(), 'Cap')
            choices.append(utility(delta[None], priv, human, original)[0])
        signals.append(np.stack(choices))
        v, report = table(frozen[b], signals[b], base)
        values.append(v)
        batches.append(report)
    values = np.stack(values)
    draws, lower = resample(values, idx, reps)
    passed = all(z['passed'] for z in batches) and bool((lower > 0.).all())
    learned = {k: dict(zip(FIELDS, v.tolist(), strict=True))
               for k, v in zip(ARMS, values.mean(0).sum(0), strict=True)}
    info = dict(batches=batches, lower=lower.tolist(), learned=learned, passed=passed)
    return info, dict(signs=np.stack(signals), values=values, draws=draws, base=base)
