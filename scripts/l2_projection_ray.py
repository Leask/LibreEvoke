"""Check old Token directions at one fixed mean Box movement on FIT."""

import fcntl
import json
import os
from pathlib import Path
import resource
import time

import numpy as np
import torch

from l1_encode import check, digest
from l2_depth_student import bank
from l2_fiqa_run import CODE, parent
from l2_guard_eval import FIELDS, target
from l2_projection_box import moved
from l2_projection_budget import KEYS, budget, interval
from l2_projection_fit import load
from l2_projection_match import RETRIEVAL
from l2_projection_probe import SEED, count_opportunities
from l2_projection_reduce import fingerprint
from l2_projection_save import replay
from l2_teacher_panel import offline

BOX_MOVE = 0.042707042975149864
BOX_NDCG = 0.6129982857448526
BOX_SHA = 'd60337b1f13ba02899d2fab89188b05822d21e99e4afb38b10427d277f2a354d'


def ray(weights, shift, goal):
    if not np.isfinite(goal) or goal < 0. or not np.isfinite(shift).all():
        raise ValueError('Invalid movement or shift')
    if not np.isfinite(weights).all() or weights.min() <= 0. or weights.shape != shift.shape:
        raise ValueError('Weights')
    np.testing.assert_allclose((weights * shift).sum(1), 0., atol=1.e-12)
    size = moved(weights, shift)
    width = np.ptp(shift, axis=1)
    cap = np.divide(.5, width, out=np.zeros_like(size), where=width > 0.)
    ceiling = float(np.mean(cap * size))
    if goal > ceiling:
        raise ValueError('Infeasible along these rays')
    low, high = 0., float(cap.max()) if goal else 0.
    for _ in range(64):
        mid = (low + high) * .5
        if np.mean(size * np.minimum(cap, mid)) < goal:
            low = mid
        else:
            high = mid
    result = shift * np.minimum(cap, high)[:, None]
    np.testing.assert_allclose(moved(weights, result).mean(), goal, atol=1.e-12, rtol=0.)
    np.testing.assert_allclose((result * weights).sum(1), 0., atol=1.e-12)
    check(np.max(np.ptp(result, axis=1)) <= .5 + 1.e-12, 'Range')
    return result, dict(scale=high, ceiling=ceiling, capped=int(((cap > 0.) & (cap <= high)).sum()),
                        fixed=int((width == 0.).sum()))


def experiment():
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '-1', 'CPU')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    t = time.monotonic()
    root, src = parent('p7503', RETRIEVAL)
    code = {p.name: digest(p) for p in CODE.iterdir() if p.is_file()}
    for k, h in src['code'].items():
        check(code[k] == h, 'Drift ' + k)
    sem, rows, _, views, split = load()
    _, _, _, dense = bank(rows, sem)
    raw, index, truth, _, key = target()
    q = raw.astype(float)
    mask = q.indices < KEYS
    np.testing.assert_array_equal(q.indices[mask], sem.indices)
    np.testing.assert_array_equal(q.data[mask], sem.data)
    weights = sem.data.reshape(-1, 64).astype(float)
    groups = split['group']
    check(len(truth) == 531 and len(set(groups)) == 243 and index.shape[0] == 297265, 'Identity')
    with np.load(root / 'retrieval.npz', allow_pickle=False) as prior:
        for k in ('fold', 'group'):
            np.testing.assert_array_equal(prior[k], split[k])
        token = prior['shift_Token']
        forward, limits = ray(weights, token, BOX_MOVE)
        shifts = dict(Token=token, Hybrid=np.zeros_like(weights), Forward=forward, Reverse=-forward)
        work, cost = budget(q, index)
        np.testing.assert_array_equal(work, prior['work_Token'])
        arms, moves = {}, {}
        for name, r in shifts.items():
            x = q.copy()
            x.data[mask] *= 1. + r.ravel()
            check(np.isfinite(x.data).all() and x.data.min() > 0., 'Code')
            np.testing.assert_allclose(x.sum(1), q.sum(1), atol=1.e-12, rtol=0.)
            np.testing.assert_array_equal(work, budget(x, index)[0])
            arms[name] = x
            moves[name] = float(moved(weights, r).mean())
        table, _ = replay(arms, index, truth, prior)
    pairs = count_opportunities(q, index, truth, rows, dense, views, shifts)
    draws = np.random.default_rng(SEED).integers(243, size=(4096, 243))
    changes = {k: interval(table['Forward'] - table[k], groups, draws) for k in ('Token', 'Hybrid', 'Reverse')}
    changes['ReverseHybrid'] = interval(table['Reverse'] - table['Hybrid'], groups, draws)
    means = {k: dict(zip(FIELDS, v.mean(0).tolist(), strict=True)) for k, v in table.items()}
    evidence = changes['Token']['ndcg']['mean'] >= .002 and all(
        changes[k]['ndcg']['ci'][0] > 0. for k in ('Token', 'Reverse'))
    recall = all(changes[k]['recall']['ci'][0] >= -.002 for k in ('Token', 'Hybrid'))
    ratio = changes['Token']['ndcg']['mean'] / (BOX_NDCG - means['Token']['ndcg'])
    return dict(parent=RETRIEVAL, index=key, rows=len(truth), groups=len(set(groups)), seed=SEED,
                code=code, cost=cost, moved=moves, pairs=pairs, differences=changes, means=means,
                box_sha=BOX_SHA, box_ndcg=BOX_NDCG, recovered=ratio, evidence=evidence, recall=recall,
                limits=limits, table_sha={k: fingerprint([v]) for k, v in table.items()},
                seconds=time.monotonic() - t, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    with Path(__file__).open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        offline()
        print(json.dumps(experiment(), sort_keys=True, allow_nan=False))
