"""Single source check for replacing global coupling with local safety."""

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
from l2_projection_bounds import TOL, margins
from l2_projection_box import activation, clip, match, moved, solve
from l2_projection_budget import KEYS, budget, interval
from l2_projection_fit import load, targets
from l2_projection_match import RETRIEVAL
from l2_projection_reduce import fingerprint
from l2_projection_save import replay
from l2_teacher_panel import offline

SEED = 28201
TRAIN = ('Box', 'Human', 'Wrong')


def training(sem, known, views, split, scores, docs, dense):
    def cpu(x):
        return torch.as_tensor(x, dtype=torch.float64, device='cpu')

    h, e = views['Token']
    weights = sem.data.reshape(-1, 64).astype(float)
    shifts = {name: np.full_like(weights, np.nan) for name in (*TRAIN, 'Clip')}
    reports = []
    for k in range(5):
        ids, common = targets(sem, known, split, scores, docs, dense, k)
        test = np.flatnonzero(split['fold'] == k)
        check(not np.intersect1d(split['group'][ids], split['group'][test]).size, 'Split')
        inputs = tuple(map(cpu, (h[ids], e[ids], *common)))
        report = {}
        for name in TRAIN:
            w, report[name] = solve(name, inputs)
            args = h[test], e[test], weights[test]
            shifts[name][test], report[name]['saturated'] = activation(w, *args)
            if name == 'Box':
                shifts['Clip'][test], _ = activation(clip(w), *args)
        reports.append(report)
    return shifts, reports


def count_opportunities(q, index, truth, rows, dense, views, shifts):
    h, e = views['Token']
    stats = {name: np.zeros(3, dtype='i8') for name in shifts}
    coverage = np.zeros(3, dtype='i8')
    corpus = index.tocsr()
    for i, (ids, grades, _) in enumerate(truth):
        local = rows['take'][rows['owner'] == i]
        np.testing.assert_array_equal(ids, rows['docid'][local])
        teacher = dense[i, local, 0]
        row = q[i:i + 1]
        own = corpus[ids][:, row.indices].toarray().astype(float)
        weights = row.data[:64]
        pos, neg = np.where(grades[:, None] > grades)
        all_diff = own[pos] - own[neg]
        old = all_diff @ row.data
        d = all_diff[:, :64]
        candidates = (old < -TOL) & (teacher[pos] - teacher[neg] > TOL)
        best = margins(weights, e[i], h[i], old, d, old)
        new = candidates & (best[:, 0] < -TOL) & (best[:, 1] > TOL)
        coverage += [candidates.sum(), new.sum(), (old > TOL).sum()]
        for name, shift in shifts.items():
            updated = old + d @ (shift[i] * weights)
            check(np.all(updated <= best[:, 1] + TOL), 'Outside box')
            stats[name] += [np.sum(candidates & (updated > TOL)), np.sum(new & (updated > TOL)),
                            np.sum((old > TOL) & (updated < -TOL))]
    np.testing.assert_array_equal(coverage, [476, 128, 4426])
    np.testing.assert_array_equal(stats['Token'], [11, 0, 13])
    return {k: dict(zip(('repairs', 'new', 'damage'), v.tolist(), strict=True)) for k, v in stats.items()}


def decide(reports, pairs, differences):
    human = all(r['Box']['human'] <= 1.e-10 for r in reports)
    new = pairs['Box']['new'] > 0
    ranking = all(v['ndcg']['mean'] >= (.005 if k == 'Hybrid' else .002)
                  and v['ndcg']['ci'][0] > 0. for k, v in differences.items() if k != 'Matched')
    recall = all(v['recall']['ci'][0] >= -.002 for k, v in differences.items() if k != 'Matched')
    direction = differences['Matched']['ndcg']['ci'][0] > 0.
    return dict(human=human, released=new, ranking=ranking, recall=recall, direction=direction,
                advance=human and new and ranking and recall and direction)


def experiment():
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '-1', 'CPU')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    t = time.monotonic()
    root, src = parent('p7503', RETRIEVAL)
    code = {p.name: digest(p) for p in CODE.iterdir() if p.is_file()}
    for k, h in src['code'].items():
        check(code[k] == h, 'Drift ' + k)
    sem, rows, known, views, split = load()
    scores, docs, _, dense = bank(rows, sem)
    shifts, reports = training(sem, known, views, split, scores, docs, dense)
    trained = time.monotonic()
    raw, index, truth, _, key = target()
    q = raw.astype(float)
    mask = q.indices < KEYS
    np.testing.assert_array_equal(q.indices[mask], sem.indices)
    np.testing.assert_array_equal(q.data[mask], sem.data)
    weights = sem.data.reshape(-1, 64).astype(float)
    groups = split['group']
    with np.load(root / 'retrieval.npz', allow_pickle=False) as prior:
        for k in ('fold', 'group'):
            np.testing.assert_array_equal(prior[k], split[k])
        shifts['Token'] = prior['shift_Token']
        shifts['Hybrid'] = np.zeros_like(weights)
        shifts['BoxSmall'], shifts['TokenSmall'] = match(weights, shifts['Box'], shifts['Token'])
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
    changes = {k: interval(table['Box'] - table[k], groups, draws)
               for k in ('Token', 'Hybrid', 'Clip', 'Wrong', 'Human')}
    changes['Matched'] = interval(table['BoxSmall'] - table['TokenSmall'], groups, draws)
    return dict(parent=RETRIEVAL, index=key, rows=len(truth), groups=len(set(groups)), seed=SEED,
                code=code, cost=cost, fits=reports, moved=moves, pairs=pairs, differences=changes,
                means={k: dict(zip(FIELDS, v.mean(0).tolist(), strict=True)) for k, v in table.items()},
                table_sha={k: fingerprint([v]) for k, v in table.items()}, torch=str(torch.__version__),
                summary=decide(reports, pairs, changes), through_fit_seconds=trained - t,
                seconds=time.monotonic() - t, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    with Path(__file__).open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        offline()
        print(json.dumps(experiment(), sort_keys=True, allow_nan=False))
