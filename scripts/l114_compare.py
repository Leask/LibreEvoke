"""Evaluate every FIT reversal and isolate effects at the same sign/budget."""

from pathlib import Path
import json

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l111_eval import interval
from l114_complete import MODELS, REPS, RUN, folds_for, identity
from l114_score import aggregate, allocate, read


def by_strength(share, q):
    """Match the share histogram, except for averaging exact ties."""
    rows = np.arange(len(share))[:, None]
    order = np.argsort(-q, axis=1, kind='stable')
    scores = q[rows, order].astype('d')
    value = np.sort(share, axis=1)[:, ::-1]
    live = np.ones_like(q, bool)
    live[:, 1:] = np.diff(scores, axis=1) != 0.
    idx = np.cumsum(live.ravel()) - 1
    pooled = np.bincount(idx, weights=value.ravel()) / np.bincount(idx)
    result = np.empty_like(share)
    result[rows, order] = pooled[idx].reshape(q.shape)
    return result


def score(f, pred):
    row = f['row']
    q = f['strength'].astype('d')
    x = f['x'] / q[row]
    lex = f['alpha'] * f['lex'].ravel()

    def win(u):
        check(np.max(abs(u)) <= .250001, 'Bounds')
        w = (q * (1. + u)).astype('f2').astype('d')
        check((w > 0.).all(), 'Support')
        gap = np.einsum('ij,ij->i', w[row], x) + lex
        return (gap > 0.).reshape(-1, 2).all(1)

    p, s, b = (pred['G_' + k] for k in ('share', 'sign', 'budget'))
    result = dict(group=f['g'], ix=np.arange(len(f['g'])), base=win(np.zeros_like(q)),
                  direct=win(pred['G_direct']), strength=win(allocate(q, s, b)),
                  ordered=win(allocate(by_strength(p, q), s, b)),
                  fixed=win(allocate(q, s, pred['fixed'])))
    for arm in MODELS:
        share, sign, budget = (pred[arm + '_' + k] for k in ('share', 'sign', 'budget'))
        result[arm] = win(allocate(share, sign, budget))
        if arm != 'G':
            result['share_' + arm] = win(allocate(share, s, b))
            result['sign_' + arm] = win(allocate(p, sign, b))
    result['rescue'] = result['G'] & ~result['base']
    result['damage'] = result['base'] & ~result['G']
    check(np.array_equal(result['base'], (f['sem'] + f['alpha'] * f['lex'] > 0.).all(1)), 'Drift')
    return result


def overlap():
    audit = receipt('attribution')
    rows = []
    for k in ('original', 'extra'):
        path = OUT / ('audit-' + k + '.npz')
        check(digest(path) == audit['files'][k], 'Audit drift')
        rows.append(read(path))
    stats = {}
    for key in ('group', 'ix'):
        parts = []
        for batch in rows:
            idx, inv = np.unique(batch[key], return_inverse=True)
            diff = batch['student'].astype('d') - batch['base']
            parts.append((idx, np.bincount(inv, weights=diff) / np.bincount(inv)))
        (i, v), (j, w) = parts
        same, x, y = np.intersect1d(i, j, return_indices=True)
        delta = v[x] - w[y]
        if key == 'ix':
            group = np.zeros(int(i.max()) + 1, int)
            group[rows[0]['ix']] = rows[0]['group']
            _, code = np.unique(group[same], return_inverse=True)
            delta = np.bincount(code, weights=delta) / np.bincount(code)
        stats[key] = dict(n=len(x), groups=len(delta), diff=interval(delta),
                          matched=[float(v[x].mean()), float(w[y].mean())],
                          unmatched=[float(v[~np.isin(i, same)].mean()), float(w[~np.isin(j, same)].mean())])
    return stats


def main():
    check(not (RUN / 'report.json').exists(), 'Already scored')
    lock = RUN / 'lock.json'
    run = json.loads((RUN / 'fit.json').read_text())
    check(digest(lock) == run['lock'] and identity() == json.loads(lock.read_text()), 'Config')
    for k, sha in run['files'].items():
        check(digest(RUN / k) == sha, k)
    path = OUT / 'fixed.npz'
    check(digest(path) == receipt('fit')['files'][str(path)], 'Fixed inputs')
    f = read(path)
    chunks = []
    for i, seed in enumerate(REPS):
        pred = read(RUN / f'r{i}.npz')
        check(np.array_equal(pred['folds'], folds_for(f['group'], seed)), 'Fold drift')
        batch = score(f, pred)
        # aggregate() pools three C rotations per seed; here one row set is a full seed.
        chunks.append(dict(**batch, split=np.full(len(f['g']), i * 3)))
    rows = {k: np.concatenate([r[k] for r in chunks]) for k in chunks[0]}
    tests = [('G', k) for k in chunks[0] if k not in ('group', 'ix', 'split', 'G', 'rescue', 'damage')]
    tests.extend((k, 'base') for k in ('direct', 'strength', 'fixed', 'ordered', 'K', 'T', 'I'))
    summary = aggregate(rows, tests, f['links'])
    summary['pooled'] = {k: float(rows[k].mean()) for k in summary['means']}
    path = RUN / 'scored.npz'
    check(not path.exists(), 'Existing scores')
    np.savez_compressed(path, **rows)
    bind(RUN / 'report.json', dict(stats=summary, overlap=overlap(), sha=digest(path),
                                  fit=digest(RUN / 'fit.json')))
    print(summary['comparisons']['G:base'])


if __name__ == '__main__':
    main()
