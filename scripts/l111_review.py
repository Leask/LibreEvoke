"""Post-lock attribution: is an interaction needed or is a bias enough?"""

from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l13_scores import SEEDS
from l15_slates import DATA, OUT, receipt
from l111_eval import interval
from l111_pairs import weights


def possible(s, l):
    """Whether any shared nonnegative lexical multiplier can win both sides."""
    threshold = np.divide(-s, l, out=np.zeros_like(s), where=l != 0.)
    low = np.maximum(0., np.where(l > 0., threshold, -np.inf).max(1))
    high = np.where(l < 0., threshold, np.inf).min(1)
    return (high > low) & ~((l == 0.) & (s <= 0.)).any(1)


def analyze(s, l, student, group, alpha):
    _, ix = np.unique(group, return_inverse=True)
    w = weights(group)
    before = s + alpha * l
    both = (before > 0.).all(1)
    signed = before.sum(1) > 0.
    tunable = possible(s, l)
    wins = np.mean([(v + alpha * l > 0.).all(1) for v in student], axis=0)
    interaction = np.mean([(v + alpha * l).sum(1) > 0. for v in student], axis=0)
    new = np.bincount(ix, weights=interaction - signed) / np.bincount(ix)
    return dict(joint=float(w @ both), offset=float(w @ signed),
                tunable=float(w @ tunable), missed_bias=float(w @ (~both & signed)),
                missed_interaction=float(w @ ~signed),
                rescues_beyond_scale=float(w @ (wins * ~tunable)),
                rescues_beyond_bias=float(w @ (wins * ~signed)),
                joint_lost=float(w @ ((1. - wins) * both)), interaction_change=interval(new))


def main():
    audit, lock = receipt('audit'), receipt('lock')
    check(audit['lock'] == digest(OUT / 'lock.json'), 'Lock')
    path = DATA / 'hold-margins.npz'
    check(audit['hold']['sha'] == digest(path), 'Pair archive')
    alpha = lock['stats']['calibration']['alpha']
    out = {}
    with np.load(path, allow_pickle=False) as z:
        for k in ('U', 'O', 'X', 'N', 'A', 'R'):
            student = [z[f'{k}-{seed}'] for seed in SEEDS]
            out[k] = analyze(z['base'], z['lexical'], student, z['groups'], alpha)
            check(abs(audit['hold']['fixed']['means']['base'][0] - out[k]['joint']) < 1.e-10,
                  'Joint replay')
    for name in ('external', 'wands'):
        path = DATA / (name + '-ranks.npz')
        check(digest(path) == audit[name]['sha'], name)
        with np.load(path, allow_pickle=False) as z:
            for k in z.files:
                ids = z[k]
                check(ids.shape[1] == 100 and ids.min() >= 0 and ids.max() < audit[name]['docs']
                      and (np.diff(np.sort(ids, axis=1)) > 0).all(), 'Invalid ranking')
    bind(OUT / 'review.json', dict(code=digest(Path(__file__)), audit=digest(OUT / 'audit.json'),
                                   attribution=out))
    print(out['X'])


if __name__ == '__main__':
    main()
