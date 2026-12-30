"""Separate query-specific fusion orientation from fitted magnitude."""

import numpy as np

from l1_encode import check
from l1246_intervene import lists, metrics
from l1251_farvote import screen
from l1264_lexreplay import CHANNELS, FIELDS, PILOT

MULT = (.5, 1., 2.)
METHODS = ('sign', 'base', 'shared', 'mirror', 'wrong')
ARMS = tuple(c + '_' + m for c in CHANNELS for m in METHODS)


def observe(g, scores):
    i, j = np.where(g[:, None] > g[None, :])
    good = scores[i] > scores[j]
    change = good[:, 2].astype(int) - good[:, 0]
    return metrics(scores, g), [int(abs(change).sum()), int(change.sum())]


def null(actions, counts):
    """Mean action distribution excluding self, plus decisive-only draws."""
    one = np.eye(3)[actions]
    wrong = one.copy()
    binary = one.copy()
    for size in np.unique(counts):
        group = np.flatnonzero(counts == size)
        decision = group[actions[group] != 1]
        for rows, out in ((group, wrong), (decision, binary)):
            if len(rows) > 1:
                out[rows] = (one[rows].sum(0) - one[rows]) / (len(rows) - 1)
    return wrong, binary


def choose(source, decisions):
    """No destination scores, activity or votes are inputs to assignment."""
    counts, votes = decisions.T
    action = np.sign(votes).astype(int) + 1
    wrong, binary = null(action, counts)
    accuracy = np.maximum(source[:, :, 0], 0.).mean(0)
    common = next(k for k in (1, 0, 2) if accuracy[k] >= accuracy.max() - 1.e-12)
    return action, wrong, binary, common


def evidence(z, binary):
    src, dst = np.sign(z[..., 1]).astype(int).transpose(3, 0, 1, 2)
    available = z[:, :, :, 0, 0] > 0
    both = (src != 0) & (dst != 0)
    probability = np.take_along_axis(binary, (dst + 1)[..., None], axis=-1)[..., 0]
    a = [available, src != 0, dst != 0, both, both & (src == dst), both * probability]
    return np.stack([v.sum((0, 1)) for v in a], axis=1).tolist()


def evaluate(data, lex, scale, previous, reference):
    n = len(data['length'])
    raw = np.empty((n, 2, 2, 2, 3, 2))
    votes = np.empty((n, 2, 2, 2, 2), dtype='i4')
    start = 0
    for r, (docs, g) in enumerate(lists(data)):
        end = start + len(docs)
        sem = docs @ data['qw'][r].astype(float)
        check(np.array_equal(sem, reference[start:end]), 'Frozen semantic scores')
        for side in range(2):
            for k in range(2):
                z = sem[:, None] + lex[start:end, k, None] * (scale[side, k] * np.array(MULT))
                for dest in range(2):
                    ix = slice(side ^ dest, None, 2)
                    key = (r, side, k, dest)
                    raw[key], votes[key] = observe(g[ix], z[ix])
        start = end
    check(start == len(lex), 'Lexical coverage')
    check(np.allclose(raw[:, :, :, 1, 1], previous[:, :, :, 1], rtol=0., atol=1.e-12), 'Reference')
    values = np.empty((n, 2, 2, len(METHODS), 2))
    binary = np.empty((n, 2, 2, 3))
    common = np.zeros((2, 2), dtype='i4')
    for side in range(2):
        for k in range(2):
            h = raw[:, side, k]
            act, weights, b, c = choose(h[:, 0], votes[:, side, k, 0])
            binary[:, side, k], common[side, k] = b, c
            held = h[:, 1]
            own = held[np.arange(n), act]
            mirror = held[np.arange(n), 2 - act]
            wrong = (held * weights[:, :, None]).sum(1)
            values[:, side, k] = np.stack([own, held[:, 1], held[:, c], mirror, wrong], axis=1)
    diff = (values - values[:, :, :, 1:2]).mean(1)
    learned = {k: dict(zip(FIELDS, a.tolist(), strict=True))
               for k, a in zip(ARMS, diff.mean(0).reshape(-1, 2), strict=True)}
    tests = [screen(x[:, :1] - x[:, 1:]) for x in diff.transpose(1, 0, 2, 3)]
    stats = dict(learned=learned, tests=tests, shared=common.tolist(), coverage=evidence(votes, binary),
                 mid=[row[:5] for row in evidence(votes[:256], binary[:256])] if n >= 256 else None,
                 passed=all(t['passed'] for t in tests))
    return stats, dict(raw=raw, votes=votes, values=values)
