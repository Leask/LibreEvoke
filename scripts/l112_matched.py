"""Post-hoc matched FIT probe: same test cases and per-query evidence count."""

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from l1_encode import bind, check, digest
from l12_witness import idle
from l15_slates import OUT, receipt
from l111_eval import interval
from l112_data import constraints, inputs, pair_inputs, teacher
from l112_opponents import partition, score
from l112_train import identity


def matched(rows, docs, usable, left, right, rng):
    """One row per query/product-pair. Match evidence count, never test outcome."""
    buckets = defaultdict(lambda: [{}, {}])
    for k in np.flatnonzero(usable & (left | right)):
        buckets[rows[k]][int(right[k])].setdefault(tuple(sorted(docs[k])), k)
    a, b = [], []
    for x, y in buckets.values():
        n = min(len(x), len(y))
        if n:
            a.extend(rng.permutation(list(x.values()))[:n])
            b.extend(rng.permutation(list(y.values()))[:n])
    a, b = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    check(len(a) and np.array_equal(rows[a], rows[b]), 'Unequal query counts')
    return a, b


def infer(linear, chosen, n):
    a, b, rows = linear
    ix = torch.as_tensor(chosen, device=a.device)
    ids, index = torch.unique(rows[ix], return_inverse=True)
    u, _ = teacher((a[ix], b[ix], index))
    full = a.new_zeros((n, a.shape[1]))
    full[ids] = u
    return full.cpu().numpy()


def audit(src, fit, linear):
    e, g, row = fit['e'], fit['g'], fit['row']
    base = (fit['sem'] + fit['alpha'] * fit['lex'] > 0.).all(1)
    usable = (linear[0].abs().sum(1) > 0.).cpu().numpy()
    docs = np.repeat(e[:, 2:], 2, axis=0)
    ids, values, overlaps, counts, sizes = [], [], [], [], []
    for seed in range(11220, 11228):
        halves = partition(e, 'product', seed)
        cross = np.repeat(~(halves[0] | halves[1]), 2)
        for k in range(2):
            held = halves[k]
            disjoint = np.repeat(halves[1 - k], 2)
            rng = np.random.default_rng(51200 + 2 * seed + k)
            a, b = matched(row, docs, usable, disjoint, cross, rng)
            mask = held & np.isin(row, row[a]).reshape(-1, 2).all(1)
            check(not np.isin(e[mask, 2:], docs[a]).any(), 'Product leakage')
            check(not held[b // 2].any(), 'Held pair in training')
            seen = {(row[j], p) for j in b for p in docs[j]}
            per_side = [any((row[j], p) in seen for p in docs[j])
                        for j in np.flatnonzero(np.repeat(mask, 2))]
            overlaps.append(np.mean(per_side))
            count = np.bincount(row[a])
            counts.append(np.mean(count[count > 0]))
            sizes.append(int(mask.sum()))
            ids.append(g[mask])
            outcomes = [score(src, fit, infer(linear, chosen, len(fit['ids'])), mask)
                        for chosen in (a, b)]
            values.append(np.column_stack((base[mask], *outcomes)))
    groups, ix = np.unique(np.concatenate(ids), return_inverse=True)
    means = [np.bincount(ix, weights=y) / np.bincount(ix) for y in np.vstack(values).T]
    base, disjoint, mixed = means
    return dict(n=len(groups), cases=[min(sizes), max(sizes)], mean_rows=float(np.mean(counts)),
                overlap=float(np.mean(overlaps)), base=float(base.mean()),
                disjoint=interval(disjoint - base), mixed=interval(mixed - base),
                contrast=interval(mixed - disjoint))


def main():
    torch.set_num_threads(1)
    idle()
    check(receipt('lock')['config'] == identity(), 'Config')
    src = inputs()
    fit = pair_inputs(src, 'fit')
    idle()
    out = audit(src, fit, constraints(fit, 'cuda'))
    out.update(lock=digest(OUT / 'lock.json'), code=digest(Path(__file__)),
               opponents=digest(Path(__file__).with_name('l112_opponents.py')))
    bind(OUT / 'matched.json', out)
    print(out)


if __name__ == '__main__':
    main()
