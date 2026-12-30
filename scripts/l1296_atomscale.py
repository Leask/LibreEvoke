"""Fit source-only calibration of document posting impacts."""

import numpy as np
from scipy.special import expit

from l1_encode import check
from l1202_crosscodes import WIDTH
from l1246_intervene import metrics
from l1294_mixreach import CELLS, outcomes

ARM = ('relative', 'raw', 'df', 'shuffle', 'scale')
ARMS = (*ARM, 'opposite', 'base')
FIELDS = ('accuracy', 'ndcg', 'wins', 'net', 'private')
SEED = 129601
RIDGE = .01
PILOT = 32


def reference(rows):
    ids, w = rows['di'], rows['dw']
    ok = ids >= 0
    freq = np.bincount(ids[ok], minlength=WIDTH)
    total = np.bincount(ids[ok], weights=w[ok], minlength=WIDTH)
    mean = total.sum() / freq.sum()
    mu = (total + 8. * mean) / (freq + 8.)
    df = np.log1p(freq) / np.log1p(len(w))
    order = np.arange(len(freq))
    groups = np.frexp(freq.astype(float))[1]
    rng = np.random.default_rng(SEED)
    for group in np.unique(groups):
        which = np.flatnonzero(groups == group)
        order[which] = rng.permutation(which)
    return np.column_stack([mu, np.full_like(mu, mean), df, mu[order]])


def centered(x, ids, bank):
    mass = x.sum(1, keepdims=True)
    check((mass > 0.).all(), 'Empty row')
    for k in range(4):
        a = bank[ids, k]
        val = a if k == 2 else x / (x + a)
        delta = x * (val - (x * val).sum(1, keepdims=True) / mass)
        check(np.max(abs(delta.sum(1))) < 1.e-10, 'Mass drift')
        yield delta
    yield x


def pairing(rows, probe):
    if not probe:
        return np.repeat(np.arange(len(rows['qi'])), rows['length']), np.arange(len(rows['di']))
    q = np.arange(len(rows['qi']))
    a = q // 2 * 10
    p = a + 2 + (q % 2) * 4
    return np.repeat(q, 6), np.column_stack([a, a + 1, p, p + 1, p + 2, p + 3]).ravel()


def score(rows, bank, coef=None, probe=False):
    """Score complete document transformations, including non-overlap slots."""
    qi, qw = rows['qi'], rows['qw']
    q, d = pairing(rows, probe)
    check((qi >= 0).all(), 'Q64')
    result, mass_error = [], 0.
    for start in range(0, len(q), 256):
        u = q[start:start + 256]
        v = d[start:start + 256]
        ids = rows['di'][v]
        x = rows['dw'][v].astype(float)
        check(((ids >= 0) == (x > 0.)).all() and (x >= 0.).all(), 'Support')
        # Local lookup, never a corpus-size document by vocabulary matrix.
        w = np.zeros((len(u), WIDTH + 1), dtype=np.float32)
        ix = np.arange(len(u))[:, None]
        w[ix, qi[u]] = qw[u]
        match = w[ix, ids].astype(float)
        del w

        def dot(z):
            return (match * z).sum(1)

        out = []
        for k, delta in enumerate(centered(x, ids, bank)):
            if coef is None:
                out.append(dot(delta))
                continue
            for t in ([coef[k], -coef[k]] if not k else [coef[k]]):
                z = x + t * delta
                rounded = z.astype('e').astype(float)
                check(np.isfinite(rounded).all() and ((rounded > 0.) == (x > 0.)).all(), 'FP16')
                err = abs(rounded.sum(1) / z.sum(1) - 1.)
                mass_error = max(mass_error, float(err.max()))
                out.append(dot(rounded))
        if coef is not None:
            out.append(out.pop(1))
        out.append(dot(x))
        result.append(np.column_stack(out))
    return np.concatenate(result), mass_error


def lex(scores, scale):
    return (scores[:, :, None] * scale.T).reshape(-1, len(CELLS))


def contrasts(rows, scores, offsets):
    start, dx, base, weight = 0, [], [], []
    for n in rows['length']:
        y = rows['grade'][start:start + n]
        i, j = np.where(y[:, None] > y[None, :])
        i, j = i + start, j + start
        start += n
        if not len(i):
            continue
        diff = scores[i] - scores[j]
        dx.append(diff[:, :-1])
        base.append(diff[:, -1:] + offsets[i] - offsets[j])
        weight.append(np.full(len(i), 1. / len(i)))
    check(start == len(scores) and weight, 'Coverage')
    return np.vstack(dx), np.vstack(base), np.concatenate(weight) / len(weight)


def fit(dx, base, weight):
    rms = float(np.sqrt(weight @ np.square(base).mean(1)))
    check(rms > 0., 'Temperature')
    z = base / rms
    prior = float(weight @ np.logaddexp(0., -z).mean(1))
    results = []
    for col in dx.T:
        x = col[:, None] / rms

        def gradient(t):
            return -weight @ (x * expit(-z - t * x)).mean(1) + RIDGE * t

        lo, hi = -.5, .5
        for _ in range(42):
            mid = (lo + hi) / 2.
            if gradient(mid) < 0.:
                lo = mid
            else:
                hi = mid
        t = (lo + hi) / 2.
        loss = weight @ np.logaddexp(0., -z - t * x).mean(1) + .5 * RIDGE * t * t
        check(loss <= prior + 1.e-12, 'Solver')
        results.append([t, gradient(t), prior - loss])
    return np.array(results), rms


def evaluate(rows, scores, offsets, margins):
    start = 0
    values = []
    for n in rows['length']:
        sl = slice(start, start + n)
        s = scores[sl, None, :] + offsets[sl, :, None]
        value = metrics(s.reshape(n, -1), rows['grade'][sl])
        values.append(value.reshape(len(CELLS), len(ARMS), 2))
        start += n
    check(start == len(scores), 'Alignment')
    values = np.stack(values)
    wins, net = outcomes(margins[:, :, :, 0, :].transpose(0, 1, 3, 2))
    private = (margins[:, :, :, 1:, :] > 0.).sum((0, 2, 3))
    by_cell = np.stack([np.maximum(0., values[:, :, :, k]).mean(0) for k in (0, 1)]
                       + [wins.sum(0), net.sum(0), private], axis=2)
    pooled = by_cell.sum(0)
    pooled[:, :2] /= len(CELLS)
    report = {k: dict(zip(FIELDS, x.tolist(), strict=True)) for k, x in zip(ARMS, pooled, strict=True)}
    return report, by_cell, values


def passed(summary):
    cand = summary['relative']
    return (all(cand[k] > summary['base'][k] for k in FIELDS[:4])
            and cand['private'] >= summary['base']['private']
            and all(cand[k] >= summary[a][k] for a in ARMS[1:] for k in FIELDS[:2])
            and all(cand[k] > summary[a][k] for a in ARMS[1:] for k in FIELDS[2:4]))
