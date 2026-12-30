"""Fit a shared query priority from finite choices, not test outcomes."""

import numpy as np

from l1_encode import check
from l1216_companions import SEED, encode, score
from l1217_oddpair import gate
from l1223_flipbudget import contrast, directions, stable, votes

ARMS = ('full', 'pool', 'masked', 'grid', 'slope', 'flipped')
FIELDS = ('norm', 'rows', 'wins', 'net', 'private', 'repairs', 'loss')


def train(margin, slope):
    u = directions()
    n = len(margin)
    check(n % 2 == 0 and margin.shape == (n, len(u), 2, 2, 2), 'Source')
    check(slope.shape == (n, len(u)), 'Slope')
    y = stable(contrast(votes(margin)['net']))
    count = abs(y).sum(1, keepdims=True)
    vote = y / np.maximum(1, count)
    actual = np.sign(contrast(margin[:, :, 0].sum(-1)))
    flip = 2 * np.random.default_rng(SEED).permutation(np.arange(n) % 2) - 1
    signals = dict(full=vote, pool=y, masked=actual * abs(vote),
                   grid=actual / len(u), slope=np.sign(slope) / len(u), flipped=flip[:, None] * vote)
    params, stats, cache = {}, {}, dict(flip=flip)
    for k, signal in signals.items():
        vectors = signal @ u
        b = vectors.sum(0)
        norm = float(np.linalg.norm(b))
        if norm <= 1.e-12:
            norm = 0.
        params[k] = b / norm if norm else np.zeros(3)
        rows = int(signal.any(1).sum())
        stats[k] = dict(norm=norm, rows=rows, beta=params[k].tolist())
        cache['votes_' + k] = signal
    return params, stats, cache


def evaluate(source, target, margin, slope):
    params, log, saved = train(margin, slope)
    w = target['qw'].astype(float)
    steps, detail = encode(source, target['qi'], w, params)
    scores, raw = score(target, steps)
    for k in ARMS:
        log[k].update(scores[k], **detail[k])
    result = dict(learned=log, scores=scores, mass=float(abs(steps['full']).sum() / w.sum()),
                  train=len(margin), test=len(target['target']))
    return result, {**saved, **raw}


def decide(result, earlier=None):
    scores = result['scores']
    if earlier is not None:
        check(scores['base'] == earlier['scores']['base'], 'Original comparisons')
        check(abs(result['mass'] - earlier['mass']) < 1.e-12, 'Transfer budget')
        scores.update({'prior_' + k: r for k, r in earlier['scores'].items() if k != 'base'})
    tests = gate(scores)
    tests['direction'] = result['learned']['full']['norm'] > 0.
    result.update(gate=tests, passed=all(tests.values()))
