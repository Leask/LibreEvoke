"""Post-mortem on the frozen L2.5a band. Not a retriever or a loss."""

import numpy as np

from l2_metrics import one, delta

EPS = 1.e-12


def inspect(scores, grades, add, drop):
    if (scores.ndim != 1 or grades.shape != scores.shape or add.shape != drop.shape
            or add.ndim != 2 or add.shape[1] != len(scores) or not len(add)
            or (add < 0).any() or (drop < 0).any()):
        raise ValueError('Expected aligned, nonnegative score contributions')
    hi, lo = np.where(grades[:, None] > grades)
    if not len(hi):
        raise ValueError('No human preference')

    def loss(z):
        return np.logaddexp(0., z[..., lo] - z[..., hi]).mean(axis=-1)

    swapped = scores + (add - drop)
    if not np.isfinite(swapped).all():
        raise ValueError('Invalid score')
    before = one(scores, grades)[0]
    value = np.array([one(x, grades)[0] for x in swapped]) - before
    change = loss(swapped) - loss(scores)
    enter = .5 * (loss(scores + add) - loss(scores - drop) + change)
    leave = change - enter
    return value, change, enter, leave


def outcome(value, change, enter, leave):
    better = change < -EPS
    good, bad = value > EPS, value < -EPS
    inc, out = enter < -EPS, leave < -EPS
    return dict(actions=len(value), can_gain=int(good.any()),
                helpful=int(good.sum()), harmful=int(bad.sum()),
                best=float(max(0., value.max())),
                best_loss=float(value[change.argmin()] if better.any() else 0.),
                uniform=float(value.mean()),
                uniform_better=float(value[better].mean() if better.any() else 0.),
                cleaner=int(better.sum()), up=int((better & good).sum()),
                down=int((better & bad).sum()),
                added_only=int((better & inc & ~out).sum()),
                removed_only=int((better & out & ~inc).sum()),
                both=int((better & inc & out).sum()),
                weak=int((better & ~inc & ~out).sum()))


def realized(selected, entrants, exits, value, change, ranking):
    if len(set(selected)) != 64 or len(value) != len(entrants) or len(exits) != len(value):
        raise ValueError('Invalid support')
    moved = np.isin(entrants, selected) & ~np.isin(exits, selected)
    return dict(moved=int(moved.sum()), helpful=int((moved & (value > EPS)).sum()),
                harmful=int((moved & (value < -EPS)).sum()),
                lower=int((moved & (change < -EPS)).sum()),
                higher=int((moved & (change > EPS)).sum()), ranking=float(ranking))


def totals(rows, averages):
    return {k: (float(np.mean([r[k] for r in rows])) if k in averages else
                sum(r[k] for r in rows)) for k in rows[0]}


def summarize(rows, arms):
    if len(rows) != 199 or set(arms) != {'C', 'Exchange', 'Shuffled'} or any(
            len(v) != len(rows) for v in arms.values()):
        raise ValueError('Roster')
    choices = totals(rows, ('uniform', 'best', 'best_loss', 'uniform_better'))
    final = {k: totals(v, ('ranking',)) for k, v in arms.items()}

    def vector(seq, field='ranking'):
        return np.array([x[field] for x in seq])

    gap = delta(vector(rows, 'best_loss'), vector(rows, 'uniform'))
    fit = {k: delta(vector(arms['Exchange']), vector(arms[k])) for k in ('C', 'Shuffled')}
    actual = final['Exchange']
    tests = dict(available=choices['best'] >= .005, selection=gap['mean'] >= .001,
                 realization=min(v['mean'] for v in fit.values()) >= .001
                 and actual['helpful'] > actual['harmful'])
    return dict(choices=choices, final=final, gap=gap, fit=fit, checks=tests)
