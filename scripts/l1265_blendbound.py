"""Separate jointly wrong channels from repairable mixture errors."""

from fractions import Fraction

import numpy as np

from l1_encode import check
from l1246_intervene import lists, metrics
from l1251_farvote import screen
from l1264_lexreplay import ARMS, CHANNELS, METHODS, PICK, PILOT

FIELDS = ('agree', 'total', 'vs_oracle')
BINS = ('pairs', 'repairs', 'damage')
BOUND = ('all', 'correct', 'impossible', 'conflicting', 'ahead')


def maxima(events, active, wanted):
    """No strict comparison can gain by landing exactly at a zero."""
    initial = active.astype('i8')
    now = np.array([initial.sum(), initial[wanted].sum()])
    best = now.copy()
    for key in sorted(events):
        now += events[key]
        best = np.maximum(best, now)
    return best


def bound(semantic, lexical, wanted):
    check(semantic.shape == lexical.shape == wanted.shape and wanted.dtype == bool, 'Pair shapes')
    rising = (semantic < 0.) & (lexical > 0.)
    falling = (semantic > 0.) & (lexical < 0.)
    events = {}
    for i in np.flatnonzero(rising | falling):
        key = -Fraction(float(semantic[i])) / Fraction(float(lexical[i]))
        bucket = events.setdefault(key, np.zeros(2, dtype='i8'))
        direction = 1 if rising[i] else -1
        bucket[0] += direction
        bucket[1] += direction * int(wanted[i])
    active = (semantic > 0.) | ((semantic == 0.) & (lexical > 0.))
    optimum, matched = maxima(events, active, wanted)
    impossible = np.count_nonzero(wanted & (semantic <= 0.) & (lexical <= 0.))
    correct = wanted.sum()
    conflict = correct - matched - impossible
    check(conflict >= 0 and matched <= optimum, 'Ordering bound')
    return np.array([optimum, correct, impossible, conflict, int(correct > optimum)], dtype='i8')


def assess(g, sem, lex, scale, old):
    i, j = np.where(g[:, None] > g[None, :])
    scores = sem + lex[:, None] * scale
    check(np.allclose(metrics(scores, g), old, rtol=0., atol=1.e-12), 'Mixed scores')
    win = scores[i] > scores[j]
    base = win[:, 1:2]
    s = sem[i, 1] - sem[j, 1]
    l = lex[i] - lex[j]
    group = (np.sign(s).astype(int) + 1) * 3 + np.sign(l).astype(int) + 1
    mask = (np.arange(9)[:, None] == group).astype('i8')
    pairs = np.broadcast_to(mask.sum(1)[:, None], (9, len(METHODS)))
    bins = np.stack([pairs, mask @ (win & ~base), mask @ (~win & base)], axis=-1)
    oracle = bound(s, l, win[:, 0])
    check(oracle[0] >= base.sum(), 'Base above scalar bound')
    gain = bins[:, :, 1] - bins[:, :, 2]
    check(np.array_equal(gain.sum(0), win.sum(0) - base.sum()), 'Partition')
    rates = np.stack([gain[0] + gain[8], gain.sum(0), win.sum(0) - oracle[0]], axis=-1) / max(len(i), 1)
    return dict(bins=bins, oracle=oracle, rates=rates)


def evaluate(data, lex, scale, steps, previous):
    rows = []
    start = 0
    for r, (docs, g) in enumerate(lists(data)):
        w = data['qw'][r].astype(float)
        for side in range(2):
            pos = np.arange(1 - side, len(g), 2)
            sem = docs[pos] @ (w + steps[r, side, PICK]).T
            for k in range(2):
                rows.append(assess(g[pos], sem, lex[start + pos, k], scale[side, k], previous[r, side, k]))
        start += len(g)
    check(start == len(lex), 'Length')
    saved = {k: np.stack([v[k] for v in rows]).reshape(-1, 2, 2, *rows[0][k].shape) for k in rows[0]}
    avg = saved['rates'].mean(1)
    tests = [screen(cell[:, :1, :1] - cell[:, 1:, :1]) for cell in avg.transpose(1, 0, 2, 3)]
    learned = {k: dict(zip(FIELDS, a.tolist(), strict=True))
               for k, a in zip(ARMS, avg.mean(0).reshape(-1, len(FIELDS)), strict=True)}
    totals = saved['bins'].sum((0, 1))[:, :, 0]
    oracle = saved['oracle'].sum((0, 1))
    return dict(learned=learned, tests=tests, totals=totals.tolist(), oracle=oracle.tolist(),
                passed=all(t['passed'] for t in tests)), saved
