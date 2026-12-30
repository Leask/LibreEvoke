"""L3.18. One-target rank exclusions and witnesses, not a retrieval model."""

from fractions import Fraction
from typing import NamedTuple

import numpy as np

from l3_supply import require
from l3_train_readout import project


RADIUS = .25
STEP = .24999


class Witness(NamedTuple):
    iteration: int
    ahead: int
    new_rivals: int


def active(scores, target, k):
    """Count a boundary tie as unknown, never as a guaranteed hit."""
    require(scores.ndim == 1 and 0 <= target < len(scores) and 0 < k < len(scores)
            and np.isfinite(scores).all() and scores.min() >= 0, 'Invalid ranking')
    if scores[target] == 0:
        return 'inactive'
    pad = max(1., float(scores.max())) * 1e-9
    gaps = scores - scores[target]
    if np.count_nonzero(gaps > pad) >= k:
        return 'miss'
    if np.count_nonzero(gaps >= -pad) <= k:  # Includes target.
        return 'hit'
    return 'boundary'


def minimum_positive(left, right):
    """Fewest strictly positive affine margins, including shared zeros."""
    left, right = np.asarray(left, float), np.asarray(right, float)
    require(left.shape == right.shape and left.ndim == 1
            and np.isfinite(left).all() and np.isfinite(right).all(), 'Endpoints')
    rising = right > 0
    falling = left > 0
    fixed = int((rising & falling).sum())
    # A line starts winning just AFTER a zero or ceases AT that zero.
    events = {}
    for i in np.flatnonzero(rising != falling):
        a, b = Fraction(float(left[i])), Fraction(float(right[i]))
        event = events.setdefault(a / (a - b), [0, 0])
        event[int(rising[i])] += 1
    count = best = int(falling.sum())
    for x in sorted(events):
        stop, start = events[x]
        count -= stop
        best = min(best, count)
        count += start
    require(count == int(rising.sum()) and fixed <= best <= count, 'Crossings')
    return fixed, best


def all_ratios(problem):
    """A sufficient veto for ALL scalar mixtures, never a proposed ratio."""
    p = problem
    semantic = p.x @ p.w
    delta = semantic - semantic[p.t]
    lex_gap = p.b - p.b[p.t]
    pad = 1e-9 * max(1., float(p.b.max()), float(semantic.max()))
    box = RADIUS * (abs(p.c) @ p.norms)
    spectral = np.array([RADIUS * np.linalg.svd(p.matrix(i), compute_uv=False).sum()
                         for i in range(len(semantic))])
    require(np.all(spectral <= box + pad), 'Spectral relaxation')
    result = {}
    for name, radius in (('box', box), ('spectral', spectral)):
        fixed, best = minimum_positive(delta - radius - pad, lex_gap - pad)
        result[name] = (fixed >= p.k, best >= p.k)
    require(all(not b or s for b, s in zip(result['box'], result['spectral'], strict=True)),
            'Ratio containment')
    return result


class Problem:
    """A different idealized matrix may serve each query, not each rival."""

    def __init__(self, inputs, impacts, lexical, target, k=10):
        keys, w, h, e = inputs
        # Validate the same feature and FP16 conventions as the real reader.
        q = project(keys, w, h, e, np.zeros((1, 128, 128)))
        keep = np.asarray(w) > 0
        self.keys, self.w = q.keys, q.weights[0]
        self.h, self.e = (np.asarray(x, dtype=np.float64)[keep] for x in (h, e))
        x = np.asarray(impacts, dtype=np.float64)
        b = np.asarray(lexical, dtype=np.float64)
        require(b.ndim == 1 and x.shape == (len(b), len(keep))
                and np.isfinite(b).all() and np.isfinite(x).all()
                and x.min() >= 0 and b.min() >= 0, 'Nonnegative scores')
        self.x, self.b = x[:, keep], b
        self.base = self.x @ self.w + self.b
        self.state = active(self.base, target, k)
        self.k, self.t = k, target
        self.gap = self.base - self.base[target]
        self.pad = max(1., float(self.base.max())) * 1e-9
        self.order = np.argsort(-self.base, kind='stable')
        self.order = self.order[self.order != target]
        self.contest = self.order[k - 1:]
        d = self.x - self.x[target]
        self.c = self.w * (d - ((d @ self.w) / self.w.sum())[:, None])
        self.norms = np.linalg.norm(self.h, axis=1) * np.linalg.norm(self.e, axis=1)
        self.qe, self.re = np.linalg.qr(self.e.T)
        self.qh, self.rh = np.linalg.qr(self.h.T)

    def matrix(self, rival):
        # Nonzero singular values equal those of the full 128 x 128 matrix.
        return (self.re * self.c[rival]) @ self.rh.T

    def blockers(self):
        """Return counts capped at k. Disputed pair signs never exclude."""
        limits = RADIUS * (np.abs(self.c) @ self.norms)
        fixed = self.gap > limits + self.pad
        n = min(self.k, int(fixed.sum()))
        m = n
        for i in self.order:
            if m == self.k or self.gap[i] <= self.pad:
                break
            if not fixed[i]:
                radius = RADIUS * np.linalg.svd(self.matrix(i), compute_uv=False).sum()
                require(radius <= limits[i] + self.pad, 'Relaxation')
                m += int(self.gap[i] > radius + self.pad)
        return n, m

    def search(self, spectral):
        """A sufficient certificate only. Exemptions are fixed before step 1."""
        a = np.zeros_like(self.w)
        small = np.zeros((len(a), len(a)))
        for step in range(32):
            ranking = self.gap + self.c @ a
            i = self.contest[np.argmax(ranking[self.contest])]
            rate = 2. / (step + 2)
            if spectral:
                u, _, v = np.linalg.svd(self.matrix(i), full_matrices=False)
                small += rate * (-STEP * (u @ v) - small)
                a = np.sum((self.re.T @ small) * self.rh.T, axis=1)
            else:
                a += rate * (-STEP * self.norms * np.sign(self.c[i]) - a)
            require(np.all(abs(a) <= RADIUS * self.norms + 1e-12), 'Offsets')
            q = self.w * (1. + a - (a @ self.w) / self.w.sum())
            require(q.min() > 0 and abs(q.sum() - self.w.sum()) <= 1e-12 * self.w.sum(),
                    'Mass')
            scores = self.x @ q + self.b
            predicted = self.gap + self.c @ a
            require(np.max(abs(scores - scores[self.t] - predicted)) < self.pad,
                    'Gap identity')
            if active(scores, self.t, self.k) != 'hit':
                continue
            if spectral:
                full = self.qe @ small @ self.qh.T
                require(np.linalg.norm(full, ord=2) <= RADIUS, 'Operator norm')
                view = project(self.keys, self.w, self.h, self.e, full[None])
                check = self.x @ view.weights[1] + self.b
                require(np.max(abs(check - scores)) < self.pad
                        and active(check, self.t, self.k) == 'hit', 'Direct projector')
                scores = check
            ahead = set(np.flatnonzero(scores > scores[self.t]))
            old = set(self.order[:self.k])
            return Witness(step + 1, len(ahead), len(ahead - old))
        return None

    def assess(self):
        if self.state != 'miss':
            return dict(state=self.state)
        box, joint = self.blockers()
        witness = None if joint == self.k else self.search(True)
        loose = None if box == self.k or witness else self.search(False)
        return dict(state=self.state, box=box, spectral=joint,
                    matrix_witness=witness, extra_box_witness=loose)
