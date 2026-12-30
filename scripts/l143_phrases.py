"""Fit a small lexical selector for product-specific contrast probes."""

from collections import Counter
import re

import numpy as np

from l1_encode import check

SEED = 14301
K = 4
NAMES = ('learned', 'flipped', 'prefix', 'distinct', 'rare', 'random', 'title')


def tokens(text):
    return re.findall(r'\w+', text.casefold())


def features(words, sibling, df, n):
    counts = Counter(words)
    peer = set(sibling)
    rows = []
    for w, tf in counts.items():
        pos = words.index(w)
        x = np.log((n + 1.) / (.5 + df[w]))
        early = 1. / (pos + 1.)
        missing = float(w not in peer)
        rows.append([early, pos / max(len(words), 1), tf, len(w), w.isnumeric(),
                     any(c.isdigit() for c in w), x, x * x, missing, x * missing,
                     early * missing, tf * missing])
    return np.asarray(rows, dtype=float).reshape(-1, 12)


def labels(texts, questions, edge):
    counts = np.zeros(len(texts), int)
    votes = [Counter() for _ in texts]
    for i, j, a, b in edge:
        votes[a].update(questions[i] - questions[j])
        votes[b].update(questions[j] - questions[i])
        counts[[a, b]] += 1
    return [np.array([v[w] / max(1, n) for w in dict.fromkeys(t)])
            for v, n, t in zip(votes, counts, texts)]


def train(rows, y, keep):
    x = np.concatenate([r for r, ok in zip(rows, keep) if ok])
    target = np.concatenate([t for t, ok in zip(y, keep) if ok])
    weights = np.concatenate([np.full(len(r), 1. / max(1, len(r)))
                              for r, ok in zip(rows, keep) if ok])
    weights /= weights.sum()
    mean = weights @ x
    scale = np.sqrt(weights @ ((x - mean) ** 2))
    norm = np.maximum(scale, 1.e-8)
    z = (x - mean) / norm
    gram = (z.T * weights) @ z
    fit = np.linalg.solve(gram + .01 * np.eye(z.shape[1]), z.T @ (weights * target))
    check(np.isfinite(fit).all(), 'Unstable regression')
    return fit / norm


def select(text, rows, weights, rng):
    words = list(dict.fromkeys(text))
    ids = np.arange(len(words))
    methods = dict(prefix=-ids, rare=rows[:, 6], distinct=rows[:, 8],
                   random=rng.random(len(words)))
    methods.update({k: rows @ w for k, w in weights.items()})
    choice = {}
    for name, score in methods.items():
        keep = np.sort(np.argsort(-score, kind='stable')[:K])
        choice[name] = tuple(words[i] for i in keep)
    choice['title'] = tuple(words)
    return choice
