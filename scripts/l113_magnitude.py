"""Post-hoc decomposition of direction and magnitude, never a promotion gate."""

from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l15_slates import OUT, receipt
from l111_eval import interval
from l113_run import setup
from l113_split import assignment, sides
from l113_teacher import broad, load, solve

DRAWS = 16


def permute(pool, impact, rng):
    """Shuffle signed values only within sign and low/high query-impact bins."""
    bins = 2 * (1 + np.sign(pool)) + (impact > np.median(impact, 1, keepdims=True))
    to = np.argsort(bins, axis=1, kind='stable')
    source = np.argsort(bins + rng.random(pool.shape), axis=1)
    result = np.empty_like(pool)
    np.put_along_axis(result, to, np.take_along_axis(pool, source, axis=1), axis=1)
    check(np.array_equal(np.sign(pool), np.sign(result)), 'Direction drift')
    return result


def exchange(fit, ix, a, b, pooled, seed):
    take = (2 * ix[:, None] + np.arange(2)).ravel()
    ids, index = np.unique(fit['row'][take], return_inverse=True)
    q = fit['strength'][ids].astype('d')
    x = fit['x'][take] / q[index]
    words = fit['alpha'] * fit['lex'][ix].ravel()
    mu = .5 * (a[ids] + b[ids])
    u = pooled[ids]

    def win(delta):
        adjusted = (q * (1. + delta)).astype('f2').astype('d')
        margin = np.einsum('ij,ij->i', adjusted[index], x) + words
        return (margin > 0.).reshape(-1, 2).all(1).astype('d')

    rng = np.random.default_rng(11350 + seed)
    moved = [permute(u, q, rng) for _ in range(DRAWS)]
    return dict(base=win(0.), pooled=win(u), mean=win(mu),
                pooled_amount=win(np.sign(mu) * abs(u)), pooled_sign=win(np.sign(u) * abs(mu)),
                scrambled=np.mean([win(z) for z in moved], axis=0),
                moves=np.mean([np.abs(z - u).sum(1)[index].reshape(-1, 2).mean(1) for z in moved], axis=0))


def panel(name, expected, fit, db, linear):
    path = OUT / (name + '.npz')
    check(digest(path) == expected, 'Prior scores')
    with np.load(path, allow_pickle=False) as z:
        old = dict(z)
    rows, order = [], []
    for seed in np.unique(old['seed']):
        pool = sides(db['pairs'], assignment(db['family'], int(seed)))
        n = len(fit['ids'])
        single = [solve(linear, pool == j, n)[0] for j in range(3)]
        for c in range(3):
            key = 'c' if name == 'broad' else 'fold'
            pos = np.flatnonzero((old['seed'] == seed) & (old[key] == c))
            combined = solve(linear, (pool >= 0) & (pool != c), n)[0]
            row = exchange(fit, old['ix'][pos], single[(c + 1) % 3], single[(c + 2) % 3],
                           combined, int(seed) * 3 + c)
            rows.append(row)
            order.append(pos)
    idx = np.concatenate(order)
    merged = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    for k in ('base', 'mean', 'pooled'):
        check(np.array_equal(merged[k], old[k][idx]), 'Replay failed: ' + k)
    _, ix = np.unique(old['group'][idx], return_inverse=True)
    scores = {k: np.bincount(ix, weights=v) / np.bincount(ix) for k, v in merged.items()}
    return dict(means={k: float(v.mean()) for k, v in scores.items()},
                versus={k: interval(scores['pooled'] - scores[k])
                        for k in ('pooled_amount', 'pooled_sign', 'scrambled')})


def provenance():
    return dict(code=digest(Path(__file__)), report=digest(OUT / 'report.json'),
                diagnostic_sha=digest(OUT / 'diagnostic.json'), draws=DRAWS)


def verify_replay(first, out):
    check(first['report'] == out['report'] and first['draws'] == out['draws'], 'Protocol drift')
    drift = {}
    for panel_name in ('broad', 'diagnostic'):
        old, new = first[panel_name], out[panel_name]
        check(old['versus'] == new['versus'], 'Contrast drift')
        a, b = old['means'].copy(), new['means'].copy()
        drift[panel_name] = b.pop('moves') - a.pop('moves')
        check(a == b, 'Ranking drift')
        # The GPU solver sums float32 terms. Only the unrounded L1
        # movement diagnostic can differ, by at most one float32 epsilon.
        check(abs(drift[panel_name]) <= np.finfo(np.float32).eps, 'Movement drift')
    return drift


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    idle()
    check(setup() == receipt('lock'), 'Changed upstream')
    src, fit, db, docs, lex = load()
    idle()
    linear = broad(src, fit, db['pairs'], docs, lex, 'cuda')
    out = provenance()
    for name, sha in [('broad', receipt('report')['files']['broad']),
                      ('diagnostic', receipt('diagnostic')['sha'])]:
        out[name] = panel(name, sha, fit, db, linear)
        print(name, out[name])
    original = OUT / 'magnitude.json'
    if original.exists():
        first = receipt('magnitude')
        out['movement_drift'] = verify_replay(first, out)
        out['original_sha'] = digest(original)
        bind(OUT / 'magnitude-verified.json', out)
    else:
        bind(original, out)


if __name__ == '__main__':
    main()
