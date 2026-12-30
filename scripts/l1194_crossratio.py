"""Within-slate contrast, invariant to per-endpoint positive scaling."""

import numpy as np

from l1_encode import check

DRAWS = 4000
SEED = 119401
FIELDS = ('rows', 'first', 'second', 'native', 'raw', 'lex', 'winner', 'strict',
          'same', 'conditional', 'chance_lo', 'lex_lo', 'winner_lo', 'same_lo')


def restrict(items, roster):
    """Keep original sequence on both axes. Labels stay out of encoding."""
    selected = []
    score_rows = []
    for n, (s, t, i, j) in enumerate(roster):
        check(s // 2 == t // 2 and s != t and i != j, 'Invalid roster')
        u = items[s // 2]
        b = [u['b'][k] for k in sorted((i, j))]
        selected.append(dict(q=u['q'], b=b, a=[[], []]))
        score_rows.append([2 * n + s % 2, 2 * n + t % 2, int(i > j), int(j > i)])
    return selected, np.array(score_rows)


def orient(scores, roster):
    s, t, i, j = roster.T
    return np.column_stack((scores[s, i], scores[s, j], scores[t, i], scores[t, j])).astype(float)


def cross(x):
    a, b, c, d = x.T
    return a * d - b * c


def credit(x):
    return .5 + .5 * np.sign(x)


def interval(x, rng):
    ix = rng.integers(len(x), size=(DRAWS, len(x)))
    return np.quantile(x[ix].mean(1), [.025, .975], axis=0).T


def evaluate(native, lex, first):
    check(native.shape == lex.shape == (len(first), 4), 'Not a rectangle')
    check(first.dtype == bool and first.any() and not first.all(), 'Missing orientation')
    check(all(np.isfinite(x).all() and (x >= 0).all() for x in (native, lex)), 'Score range')
    a, b, c, d = native.T
    u, v = a - b, c - d
    same = np.sign(u) * np.sign(v) > 0.
    z = credit(cross(native))
    check(np.array_equal(z, 1. - credit(cross(native[:, [2, 3, 0, 1]]))), 'Mirror')
    winner = credit(np.sign(u) - np.sign(v))
    lexical = credit(cross(lex))
    rng = np.random.default_rng(SEED)
    gaps = np.column_stack((z - .5, z - lexical, z - winner))
    bands = interval(gaps, rng)
    sub = interval(z[same] - .5, rng) if same.any() else np.array([-.5, .5])
    r = dict(rows=len(z), first=float(z[first].mean()), second=float(z[~first].mean()),
             native=float(z.mean()), raw=float(credit(u - v).mean()), lex=float(lexical.mean()),
             winner=float(winner.mean()), strict=float(credit(u).mean()), same=int(same.sum()),
             conditional=float(z[same].mean()) if same.any() else .5,
             chance_lo=float(bands[0, 0]), lex_lo=float(bands[1, 0]),
             winner_lo=float(bands[2, 0]), same_lo=float(sub[0]),
             intervals=np.vstack((bands, sub)).tolist())
    r['passed'] = min(r['first'], r['second']) > .5 and r['same'] >= 64 and min(
        r['chance_lo'], r['lex_lo'], r['winner_lo'], r['same_lo']) > 0.
    return r
