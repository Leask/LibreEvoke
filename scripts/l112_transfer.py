"""L1.12b: FIT-only component cross-fit of within-token teacher residuals."""

from pathlib import Path

import numpy as np
from scipy.linalg import solve
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l13_scores import SEEDS
from l15_slates import OUT, receipt
from l111_eval import interval
from l111_pairs import margins
from l112_data import apply, inputs, oracle, pair_inputs, permutation
from l112_eval import component_mean
from l112_train import identity

RIDGE = 4.


def residual(y, origins):
    """Remove per-query source means (source ids need not be consecutive)."""
    keys = origins.astype('int64') + np.arange(len(y))[:, None] * (origins.max() + 1)
    _, ix = np.unique(keys.ravel(), return_inverse=True)
    means = np.bincount(ix, weights=y.ravel()) / np.bincount(ix)
    return y - means[ix].reshape(y.shape)


def pooled_ridge(v, count, total):
    """Exactly pool repeated design rows, leaving out unseen training IDs."""
    live = count > 0.
    x = v[live].astype('d')
    gram = x.T @ (count[live, None] * x)
    coef = solve(gram + RIDGE * np.eye(x.shape[1]), x.T @ total[live], assume_a='pos')
    return v.astype('d') @ coef


def split(fit):
    side = np.repeat(fit['g'], 2)
    row = fit['row']
    g = np.empty(len(fit['ids']), dtype=side.dtype)
    g[row] = side
    check(np.array_equal(g[row], side), 'Query overlap')
    w = np.bincount(row, weights=fit['w'])
    order = np.random.default_rng(11211).permutation(np.unique(g))
    return g, w, np.array_split(order, 5)


def crossfit(fit, y, v):
    g, w, folds = split(fit)
    ids = fit['atoms']
    norm = np.linalg.norm(v, axis=1)
    vec = v / norm[:, None]
    rng = np.random.default_rng(11210)
    low = vec @ rng.standard_normal((vec.shape[1], 48), dtype='f')
    low /= np.linalg.norm(low, axis=1, keepdims=True)
    pred = {k: np.zeros_like(y) for k in ('ID', 'G', 'V', 'S41', 'S43', 'S47')}
    exposure = np.empty_like(ids)
    fold_ids = np.full(len(g), -1)
    for index, subset in enumerate(folds):
        val = np.isin(g, subset)
        train = ~val
        check((fold_ids[val] == -1).all(), 'Duplicated fold')
        fold_ids[val] = index
        atoms = ids[train].ravel()
        weight = np.repeat(w[train] / w[train].mean(), ids.shape[1])
        count = np.bincount(atoms, weights=weight, minlength=len(vec))
        total = np.bincount(atoms, weights=weight * y[train].ravel(), minlength=len(vec))
        freq = np.bincount(atoms, minlength=len(vec))
        exposure[val] = freq[ids[val]]
        pred['ID'][val] = (total / (count + RIDGE))[ids[val]]
        for key, matrix in (('G', vec), ('V', low)):
            pred[key][val] = pooled_ridge(matrix, count, total)[ids[val]]
        for seed in SEEDS:
            idx = permutation(freq, norm, np.random.default_rng(11200 + seed))
            pred[f'S{seed}'][val] = pooled_ridge(vec[idx], count, total)[ids[val]]
    check((fold_ids >= 0).all(), 'Missing fold')
    return pred, g, w, exposure, fold_ids


def quality(x, y, w):
    denom = np.sum(w * y * y)
    power = np.sum(w * x * x)
    if denom <= 0.:
        return None
    return dict(r2=float(1. - np.sum(w * (y - x) ** 2) / denom),
                cosine=float(np.sum(w * x * y) / np.sqrt(max(1.e-30, denom * power))),
                mass=float(denom))


def measure(src, fit, y, pred, g, w, freq):
    ref = (fit['sem'] + fit['alpha'] * fit['lex'] > 0.).all(1)
    full = w[:, None] * np.ones_like(y)
    energy = float(np.sum(full * y * y))
    stats, improve, joint = {}, {}, {}
    for k, raw in pred.items():
        u = residual(raw, fit['origins'])
        vals = apply(src[0][0], fit, np.clip(u, -.25, .25))
        gap = margins(vals, src[1], fit['e']) + fit['alpha'] * fit['lex']
        win = (gap > 0.).all(1)
        joint[k] = component_mean(win.astype('d') - ref, fit['g'])
        e = np.sum(full * (y ** 2 - (y - u) ** 2), axis=1)
        _, ix = np.unique(g, return_inverse=True)
        improve[k] = np.bincount(ix, weights=e) * len(np.unique(g)) / energy
        stats[k] = dict(overall=quality(u, y, full), low=quality(u, y, full * (freq <= 12)),
                        unseen=quality(u, y, full * (freq == 0)), delta=interval(joint[k]))
        check(abs(improve[k].mean() - stats[k]['overall']['r2']) < 1.e-6, 'Unequal weights')
    controls = [f'S{seed}' for seed in SEEDS]
    contrasts = {}
    for key, x in [('energy', improve), ('joint', joint)]:
        diff = x['G'] - np.mean([x[k] for k in controls], axis=0)
        contrasts[key] = dict(shuffle=interval(diff), low_dim=interval(x['G'] - x['V']),
                              identity=interval(x['G'] - x['ID']))
    return stats, contrasts


def main():
    torch.set_num_threads(2)
    idle()
    lock = receipt('lock')
    check(identity() == lock['config'], 'Upstream')
    check(not (OUT / 'transfer.json').exists(), 'Already measured')
    src = inputs()
    fit = pair_inputs(src, 'fit')
    idle()
    target, _, info = oracle(src, fit, 'cuda')
    check(abs(info['oracle'] - lock['oracle']['oracle']) < 1.e-4, 'Teacher drift')
    target = target.cpu().numpy().astype('d')
    y = residual(target, fit['origins'])
    pred, g, w, freq, folds = crossfit(fit, y, src[-1].numpy())
    stats, contrasts = measure(src, fit, y, pred, g, w, freq)
    fraction = float((w @ (y ** 2).sum(1)) / (w @ (target ** 2).sum(1)))
    path = OUT / 'transfer.npz'
    check(not path.exists(), 'Existing predictions')
    np.savez_compressed(path, folds=folds, teacher=target, freq=freq, **pred)
    out = dict(code=digest(Path(__file__)), lock=digest(OUT / 'lock.json'), sha=digest(path),
               fraction=fraction, stats=stats, contrasts=contrasts, ridge=RIDGE)
    bind(OUT / 'transfer.json', out)
    print(fraction, contrasts)
    print({k: (v['overall'], v['delta']['mean']) for k, v in stats.items()})


if __name__ == '__main__':
    main()
