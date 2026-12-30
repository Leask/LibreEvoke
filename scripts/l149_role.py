"""Positive index-time field and position weights on existing postings."""

from collections import Counter
from html import unescape
import re

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from l1_encode import check
from l123_bias import balance
from l143_phrases import tokens

CUES = {'for', 'fits', 'compatible', 'replacement', 'with'}
WIDTH = 10
ARMS = ('learned', 'scalar', 'shuffled', 'inverted', 'joint')


def roles(title, fields):
    words = tokens(title)
    counts = Counter(words)
    first = {w: i for i, w in reversed(list(enumerate(words)))}
    cue = min((i for i, w in enumerate(words) if w in CUES), default=len(words))
    brand, color, bullet, desc = [
        set(tokens(unescape(re.sub(r'<[^>]+>', ' ', (s or '')[:2000]))))
        for s in fields
    ]
    out = {}
    for w, i in first.items():
        pos = 2 if i > cue else int(i >= 3)
        shape = 3 if any(c.isdigit() for c in w) else 4 if counts[w] > 1 else 5
        group = 6 if w in brand else 7 if w in color else 8 if w in bullet or w in desc else 9
        out[w] = (pos, shape, group)
    return out


def train(sem, x, db, train_mask, mode):
    check(mode in ARMS, 'Unknown loss')
    left, design, weights = [], [], []
    for name in (('ordinary', 'dual') if mode == 'joint' else ('ordinary',)):
        ix = db[name]
        ix = ix[train_mask[ix[:, 0]]]
        check(train_mask[ix].all() and len(ix), 'Empty or split training comparison')
        a, b = ix[:, ::2].ravel(), ix[:, 1::2].ravel()
        left.append(sem[a] - sem[b])
        design.append(x[a] - x[b])
        weights.append(balance(db['group'][a]))
    scale = (-1. if mode == 'inverted' else 1.) / .03
    offset = scale * np.concatenate(left)
    z = scale * np.vstack(design)
    if mode == 'scalar':
        z = z.sum(1, keepdims=True)
    wt = np.concatenate(weights) / len(weights)

    def objective(w):
        v = offset + z @ w
        penalty = .001 / len(w)
        loss = wt @ np.logaddexp(0., -v) + penalty * np.square(w - 1.).sum()
        gradient = -(wt * expit(-v)) @ z + 2. * penalty * (w - 1.)
        return loss, gradient

    start = np.ones(z.shape[1])
    fit = minimize(objective, start, jac=True, method='L-BFGS-B',
                   bounds=[(.25, 4.)] * len(start), options=dict(gtol=1.e-8, ftol=1.e-11))
    check(fit.success and fit.fun <= objective(start)[0] + 1.e-10, str(fit.message))
    return np.broadcast_to(fit.x, (x.shape[1],)), [float(objective(start)[0]), float(fit.fun)]


def design(n, row, mass, role):
    out = np.zeros((n, WIDTH))
    for c in role.T:
        np.add.at(out, (row, c), mass / 3.)
    return out


def predict(n, row, doc, query, role, coef):
    v = (doc * coef[role].mean(1)).astype('f').astype(float)
    check(np.isfinite(v).all() and (v > 0.).all(), 'Lost posting')
    return np.bincount(row, weights=query * v, minlength=n)
