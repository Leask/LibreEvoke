"""One fitting partition only. No held retrieval or evaluation."""

import numpy as np

from l1_encode import check, digest
from l11_metrics import cut
from l2_fiqa_run import parent, run
from l2_impact import correction, gather
from l2_impact_evaluate import TRAIN
from l2_impact_fit import SLATES
from l2_impact_slates import SOURCE, cohort
from l2_repair_solver import solve, summarize
from l2_view_anchor import DOMAINS


def fit_rows(roles, q, d, slates, f):
    rows = np.flatnonzero(slates['folds'] != f)
    ids = np.array(roles['ids'])[rows]
    np.testing.assert_array_equal(ids, slates['ids'][rows])
    check(not (np.array(roles['folds'])[rows] == f).any(), 'Held row')
    domains = np.asarray(roles['sources'])[rows]
    query = cut(q[rows], 64)
    w = np.zeros((len(rows), 64), dtype=float)
    keys = np.zeros_like(w, dtype=np.int64)
    mask = np.arange(64) < np.diff(query.indptr)[:, None]
    w[mask] = query.data
    keys[mask] = query.indices
    picked = slates['doc'][f, rows]
    valid = slates['valid'][rows]
    lex = slates['lex'][f, rows]
    h = gather(d, picked, keys).astype(float)
    anchor = np.einsum('bk,bkm->bm', w, h) + lex
    fixed = slates['frozen'][f, rows]
    np.testing.assert_allclose(anchor[valid], fixed[valid], rtol=1.e-12, atol=1.e-12)
    tau = slates['tau'][f, rows, None]
    target = correction(fixed / tau, valid)
    return ids, domains, keys, w, h / tau[:, None, :], target, valid


def experiment(out):
    roles, q, d, _, _ = cohort()
    _, r = parent('p5402', TRAIN)
    root, ref = parent('a5401', SLATES)
    check(r['parent'] == SLATES and ref['parent'] == SOURCE, 'Lineage')
    with np.load(root / 'slates.npz', allow_pickle=False) as slates:
        ids, domains, keys, w, h, goal, valid = fit_rows(roles, q, d, slates, 0)
    weights, err = w.copy(), np.zeros((len(ids), 3))
    for i in range(0, len(ids), 128):
        sl = slice(i, i + 128)
        weights[sl], err[sl] = solve(w[sl], h[sl], goal[sl], valid[sl])
        if i + len(w[sl]) in (128, 512, len(w)):
            print('Projection', i + len(w[sl]), flush=True)
    metrics = summarize(err)
    fit = r['traces']['Repair-0.npz'][-1]
    np.testing.assert_allclose(fit['initial_mse'], metrics['initial'], rtol=1.e-11, atol=1.e-12)
    shared = 1. - fit['repair_mse'] / metrics['initial']
    direct = metrics['achieved'] >= .25 and metrics['achieved'] >= shared + .20
    check(not direct or metrics['upper'] >= .25 - 1.e-10, 'Certificate')
    decision = 'atom' if direct else ('retire' if metrics['upper'] < .25 else 'unresolved')
    path = out / 'fit.npz'
    with path.open('xb') as file:
        np.savez(file, ids=ids, keys=keys, w=w, weights=weights, err=err)
    per_source = {k: summarize(err[domains == k]) for k in DOMAINS}
    return dict(parent=TRAIN, fold=0, steps=256, files={path.name: digest(path)}, table=per_source,
                summary=dict(**metrics, shared=shared, decision=decision))


if __name__ == '__main__':
    run('L2.55-feasible', experiment)
