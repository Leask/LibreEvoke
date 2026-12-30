"""Account for each side and both partners on a fixed movement grid."""

import numpy as np

from l1_encode import check
from l1211_separate import evidence
from l1242_stopbound import counts
from l1259_marketcurve import ARMS, response

PILOT = 32
OPTIONS = ('context', 'prior', 'total', 'native_far', 'roll', 'raw')
FIELDS = ('grid', 'signed', 'safe', 'positive', 'safe_positive', 'repair', 'loss')
REASONS = ('own', 'partner', 'short_other', 'short_positive', 'reverse_only', 'success')


def both(s):
    return s.reshape(-1, 2).all(1)


def barriers(origin, change, radius):
    check(len(origin) % 2 == 0 and (radius >= 0.).all(), 'Pairs')
    check((abs(change) <= radius + 1.e-12).all(), 'Radius')
    live = origin + radius > 0.
    other = live.reshape(-1, 2)[:, ::-1].ravel()
    short = origin + abs(change) <= 0.
    code = np.select([~live, ~other, short & (change <= 0.), short,
                      origin + change <= 0.], np.arange(5), default=5)
    code = np.where(origin > 0., -1, code)
    exposed = live & other & (origin - radius <= 0.)
    return code, exposed


def account(zero, step, radius):
    m = zero[:, 0]
    delta = step[:, 0]
    code, exposed = barriers(m, delta, radius)
    was = both(m > 0.)
    after = both(m + delta > 0.)
    private = zero[:, 1:] > 0.

    def protected(move):
        return (~private | (zero[:, 1:] + move[:, 1:] > 0.)).all(1)

    plus = np.where(protected(step), delta, 0.)
    minus = np.where(protected(-step), -delta, 0.)
    maxima = (radius, abs(delta), np.maximum(0., np.maximum(plus, minus)),
              np.maximum(0., delta), np.maximum(0., plus))
    potential = np.stack([both(m + gain > 0.) & ~was for gain in maxima])
    grid, signed, safe, positive, chosen = potential
    check((~signed | grid).all() and (~safe | signed).all(), 'Protection')
    check((~chosen | (safe & positive)).all() and (~positive | signed).all(), 'Sign')
    flags = np.stack([*potential, after & ~was, was & ~after], axis=1)
    check((~flags[:, 5] | positive).all(), 'No-op')
    flip = (m <= 0.) & (m + delta > 0.)
    norm = np.divide(delta, radius, out=np.zeros_like(delta), where=radius > 0.)
    report = dict(zip(FIELDS, flags.sum(0).tolist(), strict=True))
    report.update(
        wrong=dict(zip(REASONS, np.bincount(code[code >= 0], minlength=6).tolist(), strict=True)),
        opportunities=int(exposed.sum()), at_risk=int((exposed & (m > 0.)).sum()),
        relevant=float(norm[exposed].sum()), irrelevant=float(norm[~exposed].sum()),
        stranded=int((flip & ~np.repeat(after, 2)).sum()),
        veto=int((positive & ~after).sum()),
    )
    return report, flags, code, exposed


def evaluate(data, steps, reference):
    w, _, private, _ = evidence(data)
    diff, radius = response(data)
    gradients = np.concatenate([diff[:, None], private * data['labels'][:, :, None]], axis=1)
    zero = (gradients * w[:, None]).sum(2)
    moves = np.einsum('tij,tkj->tki', gradients, steps)
    check(np.array_equal(steps[:, ARMS.index('context')], -steps[:, ARMS.index('reverse')]), 'Reflection')
    check(not steps[:, ARMS.index('base')].any(), 'Zero')
    if reference is not None:
        for i, k in enumerate(ARMS):
            result = counts(zero + moves[:, i])
            old = reference[k]
            check([result['w'], result['p'], result['private']] ==
                  [old['wins'], old['net'], old['private']], 'Count replay')
    report, records = {}, []
    for k in OPTIONS:
        result, flags, code, exposed = account(zero, moves[:, ARMS.index(k)], radius)
        report[k] = result
        records.append((flags, code.reshape(-1, 2), exposed.reshape(-1, 2)))
    table = {k: np.stack(a, axis=1) for k, a in zip(('flags', 'code', 'exposed'), zip(*records), strict=True)}
    return report, dict(zero=zero, moves=moves, radius=radius, **table)
