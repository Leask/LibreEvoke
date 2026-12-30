"""Locked OOF full retrieval, including four replayed controls."""

import resource
import time

import numpy as np

from l1_encode import check
from l2_fiqa_run import parent, run
from l2_guard_eval import FIELDS, target
from l2_projection_band import ANCHOR, ARMS, FIT, verified
from l2_projection_box import moved
from l2_projection_budget import KEYS, budget, interval, outcome
from l2_projection_eval import movement
from l2_projection_fit import load
from l2_projection_match import RETRIEVAL
from l2_projection_reduce import fingerprint
from l2_teacher_panel import chunk, offline

STAGE = 'L2.85c-Band-score'
SEED = 28201
CONTROLS = ('Hybrid', 'Semantic', 'Token', 'Human')


def decision(deltas):
    check(set(deltas) == {*CONTROLS, 'WrongBand'}, 'Missing comparison')
    rank = all(d['ndcg']['mean'] >= (.005 if k in ('Hybrid', 'Semantic') else .002)
               and d['ndcg']['ci'][0] > 0. for k, d in deltas.items())
    recall = all(d['recall']['ci'][0] >= -.002 for d in deltas.values())
    return dict(rank=rank, recall=recall, advance=rank and recall)


def scores(queries, index, truth, prior):
    docs = index.astype(float).T
    tables = {k: [] for k in queries}
    for i in range(0, len(truth), 16):
        end = min(i + 16, len(truth))
        for k, q in queries.items():
            batch = (q[i:end] @ docs).toarray()
            for j, row in enumerate(batch, i):
                tables[k].append(outcome(row, truth[j], j < 32))
        if end in (32, 256, len(truth)):
            for k in CONTROLS:
                np.testing.assert_allclose(np.stack(tables[k]), prior[k][:end, :4], rtol=0., atol=1.e-12)
    return {k: np.stack(v) for k, v in tables.items()}


def experiment(out):
    train, meta, pin = verified('w8504', FIT)
    check(meta['anchor'] == ANCHOR and meta['summary']['fits'] == 10, 'Wrong fit')
    base, src = parent('p7503', RETRIEVAL)
    check(src['parent'] == ANCHOR, 'Old controls')
    sem, _, _, views, split = load()
    raw, index, truth, _, key = target()
    q = raw.astype(float)
    mask = q.indices < KEYS
    np.testing.assert_array_equal(q.indices[mask], sem.indices)
    np.testing.assert_array_equal(q.data[mask], sem.data)
    weights = sem.data.reshape(-1, 64).astype(float)
    fold, groups = split['fold'], split['group']
    check(len(set(groups)) == 243 and len(truth) == 531 and index.shape[0] == 297265, 'Population')
    visits, cost = budget(q, index)
    with np.load(train / 'matrices.npz', allow_pickle=False) as rec:
        saved = dict(rec)
    with np.load(base / 'retrieval.npz', allow_pickle=False) as prior:
        for k in ('fold', 'group'):
            np.testing.assert_array_equal(prior[k], saved[k])
            np.testing.assert_array_equal(saved[k], split[k])
        for name in ('Token', 'Human'):
            np.testing.assert_array_equal(visits, prior['work_' + name])
        contrasts = {k: movement(k, views, fold, weights, saved) for k in ARMS}
        contrasts.update({k: prior['shift_' + k] for k in ('Token', 'Human')})
        semantic = q.copy()
        semantic.data[~mask] = 0.
        semantic.eliminate_zeros()
        queries = dict(Hybrid=q, Semantic=semantic)
        for k, x in contrasts.items():
            row = q.copy()
            row.data[mask] *= 1. + x.ravel()
            check(np.isfinite(row.data).all() and row.data.min() > 0., 'Support')
            np.testing.assert_allclose(row.sum(1), q.sum(1), rtol=0., atol=1.e-12)
            np.testing.assert_array_equal(budget(row, index)[0], visits)
            queries[k] = row
        start = time.monotonic()
        table = scores(queries, index, truth, prior)
        elapsed = time.monotonic() - start
    draws = np.random.default_rng(SEED).integers(243, size=(4096, 243))
    delta = {k: interval(table['Band'] - table[k], groups, draws) for k in (*CONTROLS, 'WrongBand')}
    means = {k: dict(zip(FIELDS, v.mean(0).tolist(), strict=True)) for k, v in table.items()}
    moves = {k: float(moved(weights, v).mean()) for k, v in contrasts.items()}
    files = {}
    chunk(out, files, 'retrieval.npz', **table, fold=fold, group=groups, work=visits,
          **{'shift_' + k: contrasts[k] for k in ARMS})
    return dict(parent=pin, origin=RETRIEVAL, index=key, rows=len(truth), groups=len(set(groups)), files=files,
                bootstrap_seed=SEED, means=means, differences=delta, moved=moves, summary=decision(delta),
                table_sha={k: fingerprint([v]) for k, v in table.items()}, cost=cost, replay_seconds=elapsed,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    offline()
    run(STAGE, experiment)
