"""Paired-intercept training and continuous versus grid responses."""

import numpy as np

from l1_encode import check
from l1203_masscurve import LIMIT
from l1205_pairedcurve import train
from l1211_separate import evidence
from l1216_companions import SEED, basis, companions, design, encode, score

OLD = {'old': 'full', 'neutral': 'neutral', 'oldflip': 'flipped', 'curve': 'strength'}
ARMS = ('full', 'frequency', 'strength', 'flipped', *OLD)


def reflected(matrix):
    """Hold sensitivity fixed while averaging opposite intercepts."""
    opposite = matrix.copy()
    opposite[:, :, 0] *= -1.
    return np.concatenate([matrix, opposite])


def fit(src):
    w, ids, _, h = evidence(src)
    phi = basis(w, companions(ids, ids, True))
    n = len(src['target'])
    check(n % 2 == 0, 'Unbalanced controls')
    flipped = np.random.default_rng(SEED).permutation(np.arange(n) % 2)
    params, logs, saved = {}, {}, {}
    for k in ARMS:
        key = OLD.get(k, k)
        x = design(w, h, src['target'], phi.get(key, phi['full']))
        y = dict(neutral=np.full(n, .5), flipped=flipped).get(key, np.ones(n))
        if k not in OLD:
            x, y = reflected(x), np.tile(y, 2)
        params[k], logs[k] = train(x, y)
        saved['design_' + k] = x
        saved['label_' + k] = y
    for name, old in [('full', 'old'), ('flipped', 'oldflip')]:
        wanted = np.subtract(logs[old]['gradient'], logs['neutral']['gradient'])
        check(np.max(abs(wanted - logs[name]['gradient'])) < 1.e-12, 'Odd-gradient identity')
    return params, logs, saved


def apply(bank, ids, w, params):
    weights = {k: v for k, v in params.items() if k != 'curve'}
    steps, detail = encode(bank, ids, w, weights)
    extra, info = encode(bank, ids, w, dict(full=params['full'], strength=params['curve']))
    steps['curve'], detail['curve'] = extra['strength'], info['strength']
    check(np.array_equal(abs(steps['curve']).sum(1), abs(steps['full']).sum(1)), 'Curve movement')
    f = basis(w, companions(ids, bank, False))['full']
    natural = {k: LIMIT * w * (f @ params[k]) for k in ('full', 'old', 'neutral')}
    for v in natural.values():
        check((abs(v) <= LIMIT * w).all() and np.max(abs(v.sum(1))) < 1.e-10, 'Continuous')
    return steps, detail, natural


def gate(scores):
    main = scores['full']
    result = {k: main['wins'] > v['wins'] and main['net'] > v['net']
              for k, v in scores.items() if k != 'full'}
    result['retention'] = main['private'] >= scores['base']['private']
    return result


def compare(src, dst):
    params, logs, saved = fit(src)
    w = dst['qw'].astype(float)
    steps, details, continuous = apply(src['qi'], dst['qi'], w, params)
    scores, archive = score(dst, steps)
    natural, raw = score(dst, continuous)
    for k in ARMS:
        logs[k].update(scores[k], **details[k])
    for k, move in continuous.items():
        a = raw['margin_' + k] - archive['margin_base']
        b = archive['margin_' + k] - archive['margin_base']
        use = (a != 0.) & (b != 0.)
        natural[k].update(mass=float(abs(move).sum() / w.sum()), common=int(use.sum()),
                          aligned=int((a * b > 0.).sum()), continuous=float(2 * a.mean()),
                          grid=float(2 * b.mean()))
    checks = gate(scores)
    report = dict(train=len(src['target']), test=len(dst['target']), learned=logs,
                  scores=scores, natural=natural, gate=checks, passed=all(checks.values()),
                  mass=float(abs(steps['full']).sum() / w.sum()))
    saved.update(archive)
    saved.update({'continuous_' + k: v for k, v in raw.items()})
    return report, saved
