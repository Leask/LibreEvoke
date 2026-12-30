"""Cross-fit the frozen query projection against the actual D96 index."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import time

import numpy as np
from scipy import sparse
import torch

from l1_encode import check, digest
from l2_depth_student import bank
from l2_fiqa_run import CODE, parent
from l2_guard_eval import FIELDS, target
from l2_projection import solve
from l2_projection_budget import KEYS, SEED, budget, interval, trim
from l2_projection_eval import movement
from l2_projection_fit import SEED as TRAIN_SEED
from l2_projection_fit import load, targets
from l2_projection_match import RETRIEVAL, replay
from l2_shape_fit import ranked, train_sets
from l2_teacher_panel import offline

CUT = {
    'Hybrid96': '295b954134b3aaaf8920c9f8d8509a78e1de245dfbc9c80a2de65c053c607992',
    'Token96': '8896ef63b4be7d5c3663886882fa76a314bd867dec9a64368d7f1c2784544d6a',
}
ARMS = ('Human', 'Aware', 'Wrong', 'Restore')


def sha(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def compact_split(known, split, compact, k):
    train = np.flatnonzero(split['fold'] != k)
    held = np.flatnonzero(split['fold'] == k)
    pool = train_sets(train, known, held)
    opp = np.stack([ranked(compact[i], pool, known[i][0]) for i in train])
    key = 'opponents_' + str(k)
    same = [len(set(a).intersection(b)) for a, b in zip(split[key], opp, strict=True)]
    return {**split, key: opp}, opp, float(1. - sum(same) / opp.size)


def restore_target(full, ids, opp):
    ref = full[ids[:, None], opp]
    sd = ref.std(axis=1, keepdims=True)
    check(np.isfinite(ref).all() and sd.min() > 1.e-12, 'Constant teacher')
    return (ref - ref.mean(axis=1, keepdims=True)) / sd


def train(q, known, split, views, compact, docs, full, dense):
    def cpu(x):
        return torch.as_tensor(x, dtype=torch.float64, device='cpu')

    h, e = views['Token']
    params, fits = {}, []
    for k in range(5):
        layout, opp, turnover = compact_split(known, split, compact, k)
        ids, common = targets(q, known, layout, compact, docs, dense, k)
        restore = restore_target(full, ids, opp)
        for labels in (restore, *common[-2:]):
            np.testing.assert_allclose(labels.mean(1), 0., atol=1.e-12)
            np.testing.assert_allclose(labels.std(1), 1., atol=1.e-12)
        base = tuple(map(cpu, (h[ids], e[ids], *common)))
        anchor, fit = None, {}
        for name in ARMS:
            args = (*base[:-2], cpu(restore), base[-1]) if name == 'Restore' else base
            mode = 'Token' if name in ('Aware', 'Restore') else name
            z, path, report = solve(mode, args, anchor)
            if name == 'Human':
                anchor = z
            check(np.isfinite(path).all() and (np.diff(path[:, 0]) < 0.).all(), 'Path')
            w = z.detach().cpu().numpy()
            params[name + '_' + str(k)] = w
            fit[name] = dict(**report, sha=sha(w), path_sha=sha(path))
        fits.append(dict(train=len(ids), turnover=turnover, opponents_sha=sha(opp), fit=fit))
    return params, fits


def gate(differences):
    controls = (*CUT, 'Human', 'Wrong', 'Restore')
    improved = all(differences[k]['ndcg']['mean'] >= (.005 if k in CUT else .002)
                   and differences[k]['ndcg']['ci'][0] > 0. and differences[k]['recall']['ci'][0] >= -.002
                   for k in controls)
    kept = all(differences['Token192'][k]['ci'][0] >= -.002 for k in ('ndcg', 'recall'))
    return dict(improved=improved, retained=kept, advance=improved and kept)


def score(semantic, docs, positions, views, split, param, prior):
    q, index, truth, _, _ = target()
    mask = q.indices < KEYS
    np.testing.assert_array_equal(q.indices[mask], semantic.indices)
    np.testing.assert_array_equal(q.data[mask], semantic.data)
    cut = trim(index[:, :KEYS].tocsr())
    check((cut[positions] != docs).nnz == 0, 'Bank drift')
    compact = sparse.hstack((cut, index[:, KEYS:]), format='csc', dtype=float)
    del index, cut
    q = q.astype(float)
    visits, cost = budget(q, compact)
    check(cost['postings'] == 42146282, 'Layout')
    weights = semantic.data.reshape(-1, 64).astype(float)
    result, moved = {}, {}
    for name in (*CUT, *ARMS):
        x = q.copy()
        if name in CUT:
            change = np.zeros_like(weights) if name == 'Hybrid96' else prior['shift_Token']
        else:
            change = movement(name, views, split['fold'], weights, param)
        moved[name] = float(np.mean((weights * abs(change)).sum(1) / (2. * weights.sum(1))))
        x.data[mask] *= 1. + change.ravel()
        check(x.data.min() > 0., 'Dropped keys')
        np.testing.assert_array_equal(budget(x, compact)[0], visits)
        values = replay(x, compact, truth)
        if name in CUT:
            check(sha(values) == CUT[name], 'L2.77a drift ' + name)
        result[name] = values
    for name in ('Token', 'Hybrid'):
        result[name + '192'] = prior[name][:, :4]
    return result, cost, moved


def experiment():
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '-1', 'No GPU')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(TRAIN_SEED)
    start = time.monotonic()
    path, meta = parent('p7503', RETRIEVAL)
    for k, h in meta['code'].items():
        check(digest(CODE / k) == h, 'Code drift ' + k)
    q, rows, known, views, split = load()
    full, d, lex, dense = bank(rows, q)
    docs = trim(d)
    compact = (q.astype(float) @ docs.T).toarray() + lex
    check((compact <= full).all(), 'Increasing')
    with np.load(path / 'retrieval.npz', allow_pickle=False) as prior:
        groups = split['group']
        np.testing.assert_array_equal(prior['group'], groups)
        np.testing.assert_array_equal(prior['fold'], split['fold'])
        params, fits = train(q, known, split, views, compact, docs, full, dense)
        fitted = time.monotonic()
        values, cost, moved = score(q, docs, rows['docid'], views, split, params, prior)
    draws = np.random.default_rng(SEED).integers(len(set(groups)), size=(4096, len(set(groups))))
    diffs = {k: interval(values['Aware'] - v, groups, draws) for k, v in values.items() if k != 'Aware'}
    return dict(parent=RETRIEVAL, rows=len(known), groups=len(set(groups)), seed=SEED, model_seed=TRAIN_SEED,
                code={p.name: digest(p) for p in CODE.iterdir() if p.is_file()}, fits=fits, cost=cost,
                means={k: dict(zip(FIELDS, v.mean(0).tolist(), strict=True)) for k, v in values.items()},
                table_sha={k: sha(v) for k, v in values.items()}, movement=moved,
                summary=gate(diffs), differences=diffs, through_fit_seconds=fitted - start,
                seconds=time.monotonic() - start, torch=str(torch.__version__),
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    with Path(__file__).open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        offline()
        print(json.dumps(experiment(), sort_keys=True, allow_nan=False))
