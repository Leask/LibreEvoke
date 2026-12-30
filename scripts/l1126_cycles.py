"""Remove query and product nuisance components on training exposures."""

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from l1_encode import check

ARMS = ('lexical', 'hard_grid', 'hard', 'soft', 'cycle', 'additive', 'shuffle')
SEED = 112601


def split(keys, x):
    """Orthogonally remove query and product offsets on unique observed edges."""
    n = len(x)
    check(keys.shape == (n, 2) and n > 0 and np.isfinite(x).all(), 'Input')
    _, q, nq = np.unique(keys[:, 0], return_inverse=True, return_counts=True)
    _, d, nd = np.unique(keys[:, 1], return_inverse=True, return_counts=True)
    adj = csr_matrix((np.ones(n), (q, d)), shape=(len(nq), len(nd)))
    check(adj.nnz == n, 'Duplicate training observation')
    shared = (adj @ diags(1. / nd) @ adj.T).tocsc()
    count, part = connected_components(shared, directed=False)
    keep = np.ones(len(nq), bool)
    keep[np.unique(part, return_index=True)[1]] = False
    # Eliminate product intercepts first. Pin one query per component.
    lhs = diags(nq, format='csc') - shared
    tq = np.zeros((len(nq), x.shape[1]))
    td = np.zeros((len(nd), x.shape[1]))
    np.add.at(tq, q, x)
    np.add.at(td, d, x)
    rhs = tq - adj @ (td / nd[:, None])
    a = np.zeros_like(tq)
    if keep.any():
        a[keep] = splu(lhs[keep][:, keep].tocsc()).solve(rhs[keep])
    b = (td - adj.T @ a) / nd[:, None]
    additive = a[q] + b[d]
    resid = x - additive
    rq, rd = np.zeros_like(a), np.zeros_like(b)
    np.add.at(rq, q, resid)
    np.add.at(rd, d, resid)
    err = float(max(np.abs(rq).max(), np.abs(rd).max()))
    check(err < 1.e-8 and abs((resid * additive).sum()) < 1.e-8, 'Projection')
    rank = int(n - len(nq) - len(nd) + count)
    energy = float((resid ** 2).sum() / max((x ** 2).sum(), 1.e-30))
    return resid, additive, dict(edges=n, queries=len(nq), products=len(nd),
                                 parts=int(count), rank=rank, residual=err, energy=energy)


def arms(db, keys, held, z, seed):
    rows = db['ordinary']
    use = rows[~held[rows[:, 0]]]
    ids = np.unique(use)
    check(not held[ids].any() and np.array_equal(keys[use[:, 0], 0], keys[use[:, 1], 0]), 'Split')
    observed = keys[ids]
    # Permuting item identities inside each slate leaves the exposure graph fixed.
    order = np.arange(len(ids))
    rng = np.random.default_rng(seed)
    by_q = np.argsort(observed[:, 0], kind='stable')
    for group in np.split(by_q, 1 + np.flatnonzero(np.diff(observed[by_q, 0]))):
        order[group] = rng.permutation(group)
    shuffled = observed[order]
    check(np.array_equal(shuffled[:, 0], observed[:, 0]), 'Query leakage')
    cycle, offsets, hp = split(observed, z[ids])
    null, _, aux = split(shuffled, z[ids])
    check(hp['rank'] == aux['rank'] and hp['rank'] > 0, 'No cycle support')
    hp['null_energy'] = aux['energy']
    hp['pairs'] = len(use)
    hp['singletons'] = int((np.unique(observed[:, 1], return_counts=True)[1] == 1).sum())
    matrices = {}
    for name, value in [('cycle', cycle), ('additive', offsets), ('shuffle', null)]:
        y = np.zeros_like(z)
        y[ids] = value
        matrices[name] = y
    return matrices, hp


def anchored(base, changes):
    check(len(base) == len(changes), 'Exposure')
    out = np.column_stack([base - changes.sum(1), changes])
    check(np.max(abs(out.sum(1) - base)) < 1.e-11, 'Baseline drift')
    return out
