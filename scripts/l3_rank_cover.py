"""Conservative rank exclusions for ONE target and distinct competitors.

This is an offline diagnostic, not an inference procedure or a loss.
The LP only proposes mixtures. Check witnesses against the original
float64 input coefficients as exact rationals, before subtracting rows.
"""

from fractions import Fraction
from typing import NamedTuple

import numpy as np

from l3_joint_margin import joint
from l3_supply import require


EPS = Fraction(1, 100000000)


class Conflict(NamedTuple):
    rivals: tuple
    coefficients: tuple


def rational(value):
    return Fraction.from_float(float(value))


def vector(values):
    return tuple(map(rational, values))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


class Target:
    """Row zero is the target; first len(weights) columns are original keys.

    lexical contains the *weighted* frozen lexical score. Columns must
    have the same scoring scale, including the held-out reserve columns.
    The caller binds row/key identities and actual posting counts to a
    single corpus. A subset of distinct rivals suffices for an exclusion.
    """

    def __init__(self, ids, keys, weights, lexical, impacts):
        self.ids, self.keys = np.array(ids, copy=True), np.array(keys, copy=True)
        for values in (self.ids, self.keys):
            require(values.ndim == 1 and values.dtype.kind in 'iu' and len(values)
                    and values.min() >= 0 and len(set(values)) == len(values), 'IDs')
        self.w, self.lex, self.d = (np.array(v, dtype=np.float64) for v in (weights, lexical, impacts))
        n = len(self.ids)
        require(n > 1 and self.w.ndim == 1 and 0 < self.w.size <= len(self.keys)
                and self.lex.shape == (n,) and self.d.shape == (n, len(self.keys)), 'Shape')
        require(all(np.isfinite(a).all() and a.min() >= 0 for a in (self.lex, self.w, self.d))
                and self.w.min() > 0, 'Scores')
        for a in (self.ids, self.keys, self.lex, self.w, self.d):
            a.setflags(write=False)
        self.index = {int(k): i for i, k in enumerate(self.ids) if i}
        self.exact = vector(self.w)
        self.mass = sum(self.exact)

    def _contrast(self, block):
        ids, coefficients = block
        require(0 < len(ids) == len(coefficients) and len(set(ids)) == len(ids)
                and all(type(k) is int and k in self.index for k in ids), 'Opponent IDs')
        p = vector(coefficients)
        require(min(p) > 0, 'Dual sign')
        rows = [self.index[k] for k in ids]
        scale = sum(p)

        def contrast(a):
            return rational(a[0]) - dot(p, vector(a[rows])) / scale

        return contrast(self.lex), tuple(contrast(col) for col in self.d.T)

    def _ceiling(self, offset, v, box):
        w = self.exact
        z = v[:len(w)]
        if not box:
            return offset + self.mass * max(z)
        center = dot(w, z)
        return offset + center + dot(w, [abs(x - center / self.mass) for x in z]) / 4

    def pack(self, limit, *, box):
        """Greedy, not necessarily maximum. Absence of a proof is inconclusive."""
        require(type(limit) is int and limit > 0 and type(box) is bool, 'Search parameters')
        available = np.arange(1, len(self.ids))
        out = []
        while len(available) and len(out) < limit:
            d = self.d[:, :len(self.w)]
            result = joint(self.w, d[0] - d[available], self.lex[0] - self.lex[available], box=box)
            take = result.mixture > 0
            block = Conflict(tuple(map(int, self.ids[available[take]])), tuple(map(float, result.mixture[take])))
            if self._ceiling(*self._contrast(block), box) >= -EPS:
                break
            out.append(block)
            available = available[~take]
        return tuple(out)

    def validate(self, blocks, *, box):
        """Every valid block forces a different strictly higher scoring item."""
        require(type(box) is bool, 'Weight family')
        seen = set()
        validated = []
        for block in blocks:
            b, v = self._contrast(block)
            require(not seen.intersection(block.rivals), 'Reused opponent')
            require(self._ceiling(b, v, box) < -EPS, 'No strict conflict')
            seen.update(block.rivals)
            validated.append((b, v))
        return validated

    def screen(self, blocks, df, swaps):
        """Rank bound for <= swaps drops and <= swaps adds at no extra DF.

        This relaxation even permits unused old keys and redistributing
        the entire original mass. Only use full-simplex certificates.
        """
        freq = np.asarray(df)
        n = len(self.w)
        require(freq.shape == self.keys.shape and freq.dtype.kind in 'iu' and freq.min() >= 0, 'DF')
        require(type(swaps) is int and 0 <= swaps <= n, 'Swap count')
        require(np.all((self.d > 0).sum(axis=0) <= freq), 'Impossible DF')
        conflicts = self.validate(blocks, box=False)
        freed = sum(sorted(map(int, freq[:n]), reverse=True)[:swaps])
        # Each new key can only lift blocks on which that key alone,
        # with ALL mass, reaches the tolerance boundary.
        covers = []
        union = set()
        best = [max(v[:n]) for _, v in conflicts]
        deficits = [-EPS - b - self.mass * top for (b, _), top in zip(conflicts, best, strict=True)]
        capacity_mass = Fraction(0)
        for j in range(n, len(freq)):
            cost = int(freq[j])
            if cost > freed or not swaps:
                continue
            active = {i for i, (b, v) in enumerate(conflicts) if b + self.mass * v[j] >= -EPS}
            # Include even partial improvements from keys with no solo
            # coverage. A distribution over keys is a convex combination
            # of these total normalized improvements, not their sum.
            gain = sum(max(0, v[j] - top) * self.mass / gap
                       for (_, v), top, gap in zip(conflicts, best, deficits, strict=True))
            capacity_mass = max(capacity_mass, gain)
            if active:
                union.update(active)
                covers.append((len(active), cost))
        capacity = sum(sorted((gain for gain, _ in covers), reverse=True)[:swaps])
        relaxed = fractional(covers, freed)
        recoverable = min(len(union), capacity, relaxed, int(capacity_mass))
        return dict(blocks=len(conflicts), released_work=freed, possible_union=len(union),
                    by_count=capacity, by_work=relaxed, by_mass=int(capacity_mass),
                    max_lift=recoverable,
                    rank_at_least=1 + len(conflicts) - recoverable)


def fractional(items, budget):
    """Upper bound on additive coverage, ignoring overlap and integrality."""
    total = 0
    for gain, cost in sorted(items, key=lambda x: (x[1] != 0, -Fraction(x[0], x[1] or 1))):
        if cost > budget:
            return total + gain * budget // cost
        total += gain
        budget -= cost
    return total
