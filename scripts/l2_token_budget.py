"""Separate token budgets from within-token ranking degrees of freedom."""

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l2_atom_distill import TEACHER
from l2_feasible import fit_rows
from l2_fiqa_run import parent, run
from l2_impact_fit import SLATES
from l2_impact_slates import SOURCE, cohort
from l2_repair_solver import solve, summarize
from l2_view_anchor import DOMAINS


def ownership(win, rows, keys, weight):
    out = np.zeros_like(keys)
    for i, row in enumerate(rows):
        mask = weight[i] > 0.
        out[i, mask] = win[row, keys[i, mask]].toarray().ravel()
    check((out[weight > 0.] > 0).all(), 'Missing position')
    return out


def groups(w, h, x, owner):
    """One response per winner; only within-position proportions stay fixed."""
    mapping = np.zeros_like(owner, dtype=np.int64)
    count = np.zeros(len(w), dtype=int)
    mixed = np.zeros(len(w), dtype=bool)
    for i, row in enumerate(owner):
        used = w[i] > 0.
        labels, group = np.unique(row[used], return_inverse=True)
        count[i] = len(labels)
        mapping[i, used] = group
        ratio = x[i, used] / w[i, used]
        high = np.bincount(group[ratio > 1.01], minlength=len(labels))
        low = np.bincount(group[ratio < .99], minlength=len(labels))
        mixed[i] = ((high > 0) & (low > 0)).any()
    n = count.max()
    pooled = np.zeros((len(w), n))
    target = np.zeros_like(pooled)
    docs = np.zeros((len(w), n, h.shape[2]))
    index = np.arange(len(w))[:, None], mapping
    np.add.at(pooled, index, w)
    np.add.at(target, index, x)
    np.add.at(docs, index, w[:, :, None] * h)
    docs /= np.where(pooled > 0., pooled, 1.)[:, :, None]
    np.testing.assert_allclose(np.einsum('bk,bkm->bm', pooled, docs),
                               np.einsum('bk,bkm->bm', w, h), atol=1.e-10, rtol=1.e-12)
    return pooled, docs, target, mixed, count


def kl(x, w):
    ratio = np.divide(x, w, out=np.ones_like(x), where=w > 0.)
    return (x * np.log(ratio)).sum(1) / w.sum(1)


def stats(label, err, token, random, chain, both, count):
    per_key, shared, shuffled = [summarize(a[label]) for a in (err, token, random)]
    total, between = chain[label].mean(0)
    active = label & (err[:, 0] > 0.)
    gap = per_key['achieved'] - shared['upper']
    decision = 'within' if gap >= .20 else 'mixed'
    if per_key['upper'] - shared['achieved'] <= .10:
        decision = 'between'
    return dict(key=per_key, token=shared, random=shuffled, count=float(count[label].mean()),
                within=float(1. - between / total), mixed=int(both[active].sum()), kl=float(total),
                min_gap=float(gap), decision=decision)


def experiment(out):
    root, _ = parent('u5401', SOURCE)
    a, _ = parent('a5401', SLATES)
    folder, _ = parent('f5501', TEACHER)
    roles, q, d, _, _ = cohort()
    with np.load(a / 'slates.npz', allow_pickle=False) as sf:
        ids, domains, keys, w, h, goal, valid = fit_rows(roles, q, d, sf, 0)
        rows = np.flatnonzero(sf['folds'] != 0)
    with np.load(folder / 'fit.npz', allow_pickle=False) as saved:
        for k, v in [('ids', ids), ('keys', keys), ('w', w)]:
            np.testing.assert_array_equal(saved[k], v)
        x, err = saved['weights'], saved['err']
    owner = ownership(sparse.load_npz(root / 'win.npz'), rows, keys, w)
    shuffled = owner.copy()
    for i, key in enumerate(ids):
        mask = w[i] > 0.
        shuffled[i, mask] = np.random.default_rng([25701, int(key)]).permutation(owner[i, mask])
    pool, docs, target, both, count = groups(w, h, x, owner)
    alt, other, _, _, _ = groups(w, h, x, shuffled)
    chain = np.column_stack((kl(x, w), kl(target, pool)))
    check((chain[:, 0] + 1.e-10 >= chain[:, 1]).all(), 'Conditional KL')
    token, random = np.zeros_like(err), np.zeros_like(err)
    for i in range(0, len(rows), 128):
        sl = slice(i, i + 128)
        for p, v, dest in [(pool, docs, token), (alt, other, random)]:
            _, dest[sl] = solve(p[sl], v[sl], goal[sl], valid[sl])
    for loss in (token, random):
        np.testing.assert_array_equal(loss[:, 0], err[:, 0])
        check((loss[:, 1] >= err[:, 2] - 1.e-9).all(), 'Feasible on larger basis')
    path = out / 'token.npz'
    with path.open('xb') as file:
        np.savez(file, ids=ids, token=token, random=random, chain=chain, both=both, count=count)
    args = err, token, random, chain, both, count
    table = {k: stats(domains == k, *args) for k in DOMAINS}
    return dict(parent=TEACHER, files={path.name: digest(path)}, table=table,
                summary=stats(np.ones(len(ids), dtype=bool), *args))


if __name__ == '__main__':
    run('L2.57-token', experiment)
