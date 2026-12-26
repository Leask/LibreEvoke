"""Post-screen ablation on new family assignments of the same FIT pool."""

from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l15_slates import OUT, receipt
from l111_eval import interval
from l113_run import linkage, setup
from l113_score import CUT
from l113_split import assignment, covered, sides
from l113_teacher import broad, load, solve


def components(a, b):
    live_a, live_b = abs(a) >= CUT, abs(b) >= CUT
    together = live_a & live_b
    return dict(same=together & (a * b > 0.), one=live_a ^ live_b,
                opposite=together & (a * b < 0.), weak=~(live_a | live_b))


def match_length(x, y):
    """Scale a fixed ray with box saturation, without picking its best gain."""
    size = np.linalg.norm(y, axis=1)
    least = np.min(np.where(x != 0., abs(x), np.inf), axis=1)
    lo = np.zeros(len(x))
    hi = .25 / least
    for _ in range(48):
        mid = .5 * (lo + hi)
        short = np.linalg.norm(np.minimum(abs(x) * mid[:, None], .25), axis=1) < size
        lo = np.where(short, mid, lo)
        hi = np.where(short, hi, mid)
    return np.clip(x * hi[:, None], -.25, .25)


def analyze(fit, mask, a, b, pool):
    take = np.repeat(mask, 2)
    ids, index = np.unique(fit['row'][take], return_inverse=True)
    q = fit['strength'][ids].astype('d')
    docs = fit['x'][take] / q[index]
    word = fit['alpha'] * fit['lex'][mask].ravel()
    a, b, pool = a[ids], b[ids], pool[ids]
    comp = components(a, b)
    mean = .5 * (a + b)

    def win(u):
        rounded = (q * (1. + u)).astype('f2').astype('d')
        s = np.einsum('ij,ij->i', rounded[index], docs)
        return (s + word > 0.).reshape(-1, 2).all(1).astype('d')

    def pair(x):
        return x[index].reshape(-1, 2).mean(1)

    scaled = match_length(mean, pool)
    base, full = win(0.), win(pool)
    keep = np.linalg.norm(pool, axis=1)
    out = dict(base=base, pooled=full, mean=win(mean), agree=win(mean * comp['same']),
               scale=win(scaled), mean_sign=win(np.sign(mean) * abs(pool)),
               lost=base * (1. - full), fixed=(1. - base) * full,
               mismatch=pair(abs(np.linalg.norm(scaled, axis=1) - keep) > 1.e-6))
    for k, sel in comp.items():
        out[k] = win(pool * sel)
        out['without_' + k] = win(pool * ~sel)
        out['count_' + k] = pair(sel.sum(1))
        out['energy_' + k] = pair(((pool * sel) ** 2).sum(1))
    out['mean_without_conflict'] = win(mean * ~comp['opposite'])
    out['active'] = pair(keep > CUT)
    out['group'] = fit['g'][mask]
    return out


def summarize(rows, links):
    g, ix = np.unique(rows['group'], return_inverse=True)
    count = np.bincount(ix)
    macro = {k: np.bincount(ix, weights=v) / count for k, v in rows.items()
             if k not in ('group', 'ix', 'seed', 'fold')}
    groups, codes = np.unique(links[g], return_inverse=True)
    sizes = np.bincount(codes)
    small = codes != np.argmax(sizes)
    comparisons = {}
    for k in ('base', 'agree', 'mean', 'scale', 'mean_sign', 'without_one',
              'without_same', 'without_opposite', 'without_weak', 'mean_without_conflict'):
        delta = macro['pooled'] - macro[k]
        linked = np.bincount(codes, weights=delta) / sizes
        comparisons[k] = dict(**interval(delta), linked=interval(linked),
                              smaller=float(delta[small].mean()) if small.any() else None)
    return dict(means={k: float(v.mean()) for k, v in macro.items()}, comparisons=comparisons,
                groups=len(g), linked=len(groups), largest=int(sizes.max()))


def main():
    torch.set_num_threads(2)
    idle()
    report = receipt('report')
    check(report['lock'] == digest(OUT / 'lock.json') and receipt('lock') == setup(), 'Upstream')
    check(not (OUT / 'diagnostic.json').exists(), 'Existing ablation')
    src, fit, db, docs, lex = load()
    idle()
    linear = broad(src, fit, db['pairs'], docs, lex, 'cuda')
    e, pairs = db['edges'], db['pairs']
    batches = []
    for seed in range(11400, 11416):
        buckets = assignment(db['family'], seed)
        s, p = sides(e, buckets), sides(pairs, buckets)
        n = len(fit['ids'])
        single = [solve(linear, p == i, n)[0] for i in range(3)]
        for c in range(3):
            mask = covered(e, s, pairs[:, 0], p, c)
            pooled = solve(linear, (p != c) & (p >= 0), n)[0]
            values = analyze(fit, mask, single[(c + 1) % 3], single[(c + 2) % 3], pooled)
            values.update(seed=np.full(mask.sum(), seed), fold=np.full(mask.sum(), c),
                          ix=np.flatnonzero(mask))
            batches.append(values)
    rows = {k: np.concatenate([r[k] for r in batches]) for k in batches[0]}
    result = summarize(rows, linkage(db))
    path = OUT / 'diagnostic.npz'
    check(not path.exists(), 'Existing archive')
    np.savez_compressed(path, **rows)
    result.update(code=digest(Path(__file__)), sha=digest(path), report=digest(OUT / 'report.json'))
    bind(OUT / 'diagnostic.json', result)
    print(result['means'])


if __name__ == '__main__':
    main()
