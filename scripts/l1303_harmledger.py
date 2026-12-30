"""Locate recurring loss and bound what a query-level veto can do."""

import numpy as np

from l1_encode import check
from l1211_separate import evidence
from l1294_mixreach import margins
from l1302_sourceboot import DRAWS, move, totals

ARMS = ('reference', 'protect', 'free')
FIELDS = ('wins', 'net', 'private')
PILOT = 16
QUORUM = 96


def reconstruct(rows, x, coef, reference, frozen):
    w, _, private, target = evidence(rows)
    n = len(w)
    y = np.column_stack([rows['target'], -rows['target']]).ravel()
    signs = np.column_stack([y, rows['labels']])
    check(np.array_equal(signs, frozen['signs'][:n]), 'Order')
    z = np.concatenate([target[:, None], private], axis=1) * signs[:, :, None]
    base, _ = margins((z * w[:, None]).sum(-1), signs, frozen['lexical'][:, :n], frozen['scale'])
    changes, stability = [], []
    for q in range(n):
        delta = move(q, rows, x, coef, reference)[::3] - w[q]
        cost = abs(delta[0]).sum()
        check(cost > 0. and (abs(delta).sum(1) == cost).all(), 'Movement')
        gap = abs(delta[1:] - delta[0]).sum(1)
        stability.append(1. - gap.mean() / (2. * cost))
        changes.append(z[q] @ delta.T)
    shift = np.array(changes).reshape(-1, 2, 3, DRAWS + 1)
    return base, shift, np.array(stability).reshape(-1, 2)


def tally(scores):
    return totals(scores[..., None])[..., 0, :]


def ledger(base, shift, stability):
    check(shift.shape == (len(base), 2, 3, DRAWS + 1), 'Shifts')
    check(base.shape == (len(base), 4, 2, 3), 'Base')
    moved = base[..., None] + shift[:, None]
    before, after = base[..., None] > 0., moved > 0.
    losses = (before & ~after)[:, :, :, 1:]
    repairs = (~before & after)[:, :, :, 1:]
    safe = ~losses[..., 0].any((1, 3))
    better = shift[:, :, 0, 0] >= 0.
    take = safe & better
    baseline = tally(base[..., None])
    effects = tally(moved) - baseline
    policies = np.stack([np.ones_like(take), take, better], axis=-1)
    scored = base[..., None] + shift[:, None, :, :, :1] * policies[:, None, :, None, :]
    result = tally(scored) - baseline
    check(np.array_equal(result[:, 0], effects[:, 0]), 'Reference')
    check((result[:, 1] >= 0.).all() and (result[:, 2, :2] >= result[:, 1, :2]).all(), 'Ceiling')
    check(not (before[..., 0][:, :, :, 1:] & (scored[:, :, :, 1:, 1] <= 0.)).any(), 'Protection')
    new = (scored[:, :, :, 0, 1] > 0.).all(2) & ~(base[:, :, :, 0] > 0.).all(2)
    need = new[:, :, None] & (base[:, :, :, 0] <= 0.)
    supply = need.sum(1)
    harm = losses[..., 0].sum((1, 3))
    check(not ((supply > 0) & (harm > 0)).any(), 'No overlap')
    return dict(base=base, shift=shift, stability=stability, loss=losses[..., 1:].sum(-1),
                repair=repairs[..., 1:].sum(-1), harm=harm, supply=supply, effects=effects,
                result=result, policies=policies, fixed=losses[..., 0])


def order(stability, supply, harm):
    a = np.repeat(stability.ravel(), supply.ravel())
    b = np.repeat(stability.ravel(), harm.ravel())
    if not len(a) or not len(b):
        return None
    return float(((a[:, None] > b) + .5 * (a[:, None] == b)).mean())


def summary(saved):
    loss, repair = saved['loss'], saved['repair']
    values = saved['result'].sum(0)
    learned = {k: dict(zip(FIELDS, a.tolist(), strict=True)) for k, a in zip(ARMS, values, strict=True)}
    stable = loss >= QUORUM
    fixed = saved['fixed']
    probability = order(saved['stability'], saved['supply'], saved['harm'])
    info = dict(
        gross=int(loss.sum()), recurring=int(loss[stable].sum()), recovered=int(repair.sum()),
        stable_cells=int(stable.sum()), stable_pairs=int(stable.any(1).sum()),
        touched_pairs=int((loss > 0).any(1).sum()), fixed_pairs=int(fixed.any(1).sum()),
        fixed_loss=int(fixed.sum()), fixed_stable=int((fixed & stable).sum()),
        supply=int(saved['supply'].sum()), probability=probability,
    )
    passed = learned['protect']['wins'] >= 5 and probability is not None and probability >= .60
    return dict(learned=learned, info=info, passed=passed)
