"""Replay fixed heads on the untouched suffix of an existing TRAIN roster."""

import numpy as np

from l1_encode import check
from l1293_pairhybrid import CHANNELS, index, score, tokens
from l1296_atomscale import ARMS as OLD

ARMS = (*OLD, 'logistic', 'foreign')
CHECKS = ('base', 'raw', 'opposite')
PILOT = 32
N = 2048
TOTAL = dict(es=2316, jp=3650)
DRAWS = 4096
SEED = 129801


def verify(manifest, n):
    rows = manifest['rows']
    check(len(rows) == n == len(manifest['grades']), 'Roster size')
    seen_q = set(manifest['excluded'])
    seen_f = set(manifest['reserved'])
    seen_p = set()
    for (q, _, items), labels in zip(rows, manifest['grades'], strict=True):
        check(q not in seen_q and len(labels) == len(items), 'Roster query')
        seen_q.add(q)
        for product, family in items:
            check(product not in seen_p and family not in seen_f, 'Repeated product or family')
            seen_p.add(product)
            seen_f.add(family)
    return len(seen_p)


def lexical(parts, previous):
    docs = [t for _, titles, _, _ in parts[:N // PILOT] for t in titles]
    columns = []
    for k, channel in enumerate(CHANNELS):
        ref = index(docs, channel)
        values = []
        for qs, titles, lengths, _ in parts:
            it = iter(titles)
            for query, length in zip(qs, lengths, strict=True):
                q = tokens(query, channel)
                for _ in range(length):
                    values.append(score(q, tokens(next(it), channel), ref)[0])
            check(next(it, None) is None, 'Title alignment')
        x = np.array(values)
        check(np.max(abs(x[:len(docs)] - previous[:, k])) < 1.e-10, 'Reference drift')
        columns.append(x[len(docs):])
    return np.column_stack(columns)


def intervals(values):
    """Bootstrap whole slates, preserving the four correlated cells."""
    per = np.maximum(values, 0.).mean(1)
    judge = per[:, :1, :] - per[:, [ARMS.index(k) for k in CHECKS]]
    rng = np.random.default_rng(SEED)
    draws = np.empty((DRAWS, len(CHECKS), 2))
    for start in range(0, DRAWS, 64):
        ids = rng.integers(len(per), size=(64, len(per)))
        draws[start:start + 64] = judge[ids].mean(1)
    lo, hi = np.quantile(draws, [.025, .975], axis=0)
    averages = judge.mean(0)
    check(np.isfinite(draws).all(), 'Invalid draw')
    return {k: [averages[i].tolist(), lo[i].tolist(), hi[i].tolist()]
            for i, k in enumerate(CHECKS)}, draws


def verdict(summary, ci):
    sign = all(min(ci[k][0]) > 0. for k in ('base', 'opposite'))
    identity = sign and min(ci['raw'][1]) > 0.
    top = summary['relative']
    good = (identity and top['private'] >= summary['base']['private']
            and all(top[k] >= summary[a][k] for a in ARMS[1:] for k in ('accuracy', 'ndcg'))
            and all(top[k] > summary[a][k] for a in ARMS[1:] for k in ('wins', 'net')))
    return dict(sign=sign, identity=identity, passed=good)
