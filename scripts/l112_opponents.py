"""L1.12c. Same FIT queries, different competitors, no student."""

from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l15_slates import OUT, receipt
from l111_eval import interval
from l111_pairs import margins
from l112_data import apply, constraints, inputs, pair_inputs, teacher
from l112_train import identity
from l112_transfer import residual


def partition(e, mode, seed):
    docs = e[:, 2:]
    rng = np.random.default_rng(seed)
    if mode == 'product':
        side = rng.integers(2, size=docs.max() + 1)[docs]
        return [(side == k).all(1) for k in (0, 1)]
    check(mode == 'pair', 'Unknown split')
    ids = np.unique(np.sort(docs, axis=1), axis=0, return_inverse=True)[1].ravel()
    side = rng.integers(2, size=ids.max() + 1)[ids]
    return [side == k for k in (0, 1)]


def learn(linear, mask, n):
    a, b, rows = linear
    take = torch.as_tensor(np.repeat(mask, 2), device=rows.device)
    ids, row = torch.unique(rows[take], return_inverse=True)
    value, _ = teacher((a[take], b[take], row))
    full = a.new_zeros((n, a.shape[1]))
    full[ids] = value
    return full.cpu().numpy().astype('d')


def score(src, fit, delta, mask):
    q = apply(src[0][0], fit, np.clip(delta, -.25, .25))
    m = margins(q, src[1], fit['e'][mask]) + fit['alpha'] * fit['lex'][mask]
    return (m > 0.).all(1)


def run(src, fit, linear, mode):
    e = fit['e']
    g = fit['g']
    base = (fit['sem'] + fit['alpha'] * fit['lex'] > 0.).all(1)
    groups, results = [], []
    names = ['base', 'same', 'other', 'reverse', 'shared', 'residual', 'rescued', 'broken', 'active']
    supports = []
    overlap = []
    for seed in range(11220, 11228):
        halves = partition(e, mode, seed)
        teachers = [learn(linear, part, len(fit['ids'])) for part in halves]
        for i, held in enumerate(halves):
            train = halves[1 - i]
            mask = held & np.isin(e[:, :2], e[train, :2]).all(1)
            docs = np.isin(e[mask, 2:], e[train, 2:])
            check(mode != 'product' or not docs.any(), 'Product leak')
            check(not (held & train).any() and mask.any(), 'No support')
            overlap.append(docs.any(1).mean())
            delta = teachers[1 - i]
            diff = residual(delta, fit['origins'])
            same = score(src, fit, teachers[i], mask)
            other = score(src, fit, delta, mask)
            shared = score(src, fit, delta - diff, mask)
            atom = score(src, fit, diff, mask)
            reverse = score(src, fit, -delta, mask)
            change = (np.abs(delta).max(1) > 1.e-6)[fit['row']].reshape(-1, 2)[mask].any(1)
            ref = base[mask]
            groups.append(g[mask])
            supports.append(int(mask.sum()))
            results.append(np.column_stack([ref, same, other, reverse, shared, atom, ~ref & other,
                                            ref & ~other, change]))
    # Resampled splits and both directions are repeated measures, not extra clusters.
    unique, ix = np.unique(np.concatenate(groups), return_inverse=True)
    counts = np.bincount(ix)
    macro = {k: np.bincount(ix, weights=col) / counts
             for k, col in zip(names, np.vstack(results).T, strict=True)}
    effects = {k: interval(macro[k] - macro['base']) for k in names[1:6]}
    return dict(means={k: float(v.mean()) for k, v in macro.items()}, effects=effects,
                n_clusters=len(unique), n_range=[min(supports), max(supports)],
                overlap_mean=float(np.mean(overlap)), repeats=8)


def main():
    torch.set_num_threads(1)
    idle()
    check(receipt('lock')['config'] == identity(), 'Source')
    check(not (OUT / 'opponents.json').exists(), 'Repeated probe')
    src = inputs()
    fit = pair_inputs(src, 'fit')
    idle()
    linear = constraints(fit, 'cuda')
    out = dict(code=digest(Path(__file__)), lock=digest(OUT / 'lock.json'),
               transfer=digest(Path(__file__).with_name('l112_transfer.py')))
    for mode in ('pair', 'product'):
        out[mode] = run(src, fit, linear, mode)
        print(mode, out[mode])
    bind(OUT / 'opponents.json', out)


if __name__ == '__main__':
    main()
