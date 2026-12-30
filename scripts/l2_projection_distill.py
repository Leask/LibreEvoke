"""Train on held-fold-safe competitors, then retrieve once without them."""

import fcntl
import json
import os
from pathlib import Path
import resource
import time

import numpy as np

from l1_encode import check, digest
from l2_fiqa_run import CODE, parent
from l2_guard_eval import FIELDS, target
from l2_projection_budget import KEYS, budget, interval
from l2_projection_eval import movement, restore
from l2_projection_fit import load
from l2_projection_front import competitors, leaders, losses, moments, offsets, omission, solve
from l2_projection_match import RETRIEVAL
from l2_projection_reduce import fingerprint, statistics, transform
from l2_projection_save import replay
from l2_teacher_panel import offline

SEED = 28001
NAMES = ('Front', 'Random', 'Wrong')
TOKEN = 'f20aa2424d2d8cb4102eeb287821e758e499bc27e0b15eefb7414aed87c29244'
TABLE = '8421983ee88eebb26034f8b7d7efd9e76f3f6667608c48441680c919aa00ef04'
MASK = '5d4c59185978113542b744876ec8bfceb05d00bb22ee813c62acff6a143da0a4'
STAT = '9c879d89ab4a333904e89c7d4abfe8488707a6040fcbfd6e23db3c2bcb7b5c45'


def samples(token, mask, docs, transposed, eligible, keys, weights, keep, fold):
    rng = np.random.default_rng(SEED + fold)
    data, controls, mined = [], [], []
    for a in range(0, len(keep), 16):
        left = (token[a:a + 16] @ transposed).toarray()
        right = (mask[a:a + 16] @ transposed).toarray()
        for j, (s, t) in enumerate(zip(left, right, strict=True)):
            i = a + j
            head, rnd = competitors(s, t, eligible, rng)
            if i < 2:
                for scores in (s, t):
                    expected = eligible[np.argsort(-scores[eligible], kind='stable')[:64]]
                    np.testing.assert_array_equal(expected, leaders(scores, eligible))
            ids = np.r_[head, rnd]
            x = docs[ids][:, keys[i]].toarray() * weights[i]
            np.testing.assert_allclose(x[:, ~keep[i]].sum(1), s[ids] - t[ids], rtol=0., atol=1.e-12)
            data.append(moments(x[:len(head)], keep[i], i < 32))
            controls.append(moments(x[len(head):], keep[i], i < 32))
            mined.append(ids)
    meta = dict(count=int(sum(map(len, mined)) // 2), sha=fingerprint([np.array(list(map(len, mined))), *mined]))
    return tuple(map(np.stack, zip(*data))), tuple(map(np.stack, zip(*controls))), meta


def distill(q, sem, index, views, split, model, eligible, old):
    df = np.diff(index.indptr).astype('i8')
    stats = statistics(index[:, :KEYS])
    check(fingerprint(stats) == STAT, 'Corpus drift')
    keys = sem.indices.reshape(-1, 64)
    base = sem.data.reshape(-1, 64).astype(float)
    positions = q.indices < KEYS
    np.testing.assert_array_equal(q.indices[positions], keys.ravel())
    np.testing.assert_array_equal(q.data[positions], base.ravel())
    e = views['Token'][1]
    check(e.shape == (531, 64, 128), 'Directions')
    folds = split['fold']
    work = budget(q, index)[0]
    np.testing.assert_array_equal(work, old['work_Token'])
    docs, transposed = index.tocsr(), index.astype(float).T
    saved = {k: np.full_like(base, np.nan) for k in ('Token', 'Mask', *NAMES)}
    errors = {k: np.full(len(base), np.nan) for k in ('Mask', *NAMES)}
    reports = []
    for k in range(5):
        fit, test = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        check(not np.intersect1d(split['group'][fit], split['group'][test]).size, 'Leak')
        shift = movement('Token', views, np.full_like(folds, k), base, model)
        np.testing.assert_array_equal(shift[test], old['shift_Token'][test])
        weights = base * (1. + shift)
        token = q.copy()
        token.data[positions] = weights.ravel()
        masks, _ = transform(token, df, stats, work)
        mask = masks['Mask']
        keep = np.stack([np.isin(row, mask.indices[a:b]) for row, a, b in
                         zip(keys, mask.indptr[:-1], mask.indptr[1:], strict=True)])
        kept = weights * keep
        np.testing.assert_array_equal(kept[keep], mask.data[mask.indices < KEYS])
        saved['Token'][test], saved['Mask'][test] = weights[test], kept[test]
        m = omission(e, weights - kept)
        front, random, log = samples(token, mask, docs, transposed, eligible, keys, weights, keep, k)
        errors['Mask'][test] = front[2][test]
        for name in NAMES:
            train = random if name == 'Random' else front
            inputs = tuple(x[fit] for x in train)
            owners = np.roll(fit, 1) if name == 'Wrong' else fit
            w, trace = solve(e[fit], m[owners], inputs)
            r = offsets(e[test], m[test], w)
            check(np.max(abs(r)) <= .25 + 1.e-10, 'Multiplier')
            saved[name][test] = kept[test] * (1. + r)
            errors[name][test] = losses(tuple(x[test] for x in front), r)
            log[name] = dict(before=trace[0, 1], after=trace[-1, 1], gap=trace[-1, 2],
                             steps=len(trace) - 1, norm=float(np.linalg.norm(w, 2)),
                             matrix=fingerprint([w]), path=fingerprint([trace]))
        reports.append(log)
    arms = dict(Hybrid=q)
    for name, weights in saved.items():
        check(np.isfinite(weights).all(), 'Missing fold')
        x = q.copy()
        x.data[positions] = weights.ravel()
        x.eliminate_zeros()
        check((x.data > 0.).all() and (x[:, KEYS:] != q[:, KEYS:]).nnz == 0, 'Keys')
        arms[name] = x
    for name in NAMES:
        np.testing.assert_array_equal(arms[name].indices, arms['Mask'].indices)
        np.testing.assert_array_equal(arms[name].indptr, arms['Mask'].indptr)
    return arms, reports, {k: float(x.mean()) for k, x in errors.items()}


def decide(changes, errors, costs):
    restored = errors['Front'] <= .9 * errors['Mask'] and errors['Mask'] > 0.
    controls = all(changes[k]['ndcg']['ci'][0] > 0. for k in ('Wrong', 'Mask', 'Random'))
    hybrid = changes['Hybrid']['ndcg']['mean'] >= .005 and changes['Hybrid']['ndcg']['ci'][0] > 0.
    cheaper = all(costs['Front'][k] <= .9 * costs['Token'][k] for k in ('mean', 'p95'))
    retained = all(changes['Token'][k]['ci'][0] >= -.002 for k in ('ndcg', 'recall'))
    return dict(restored=restored, controls=controls, hybrid=hybrid, retained=retained, cheaper=cheaper,
                advance=restored and controls and hybrid and retained and cheaper)


def experiment():
    start = time.monotonic()
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '-1', 'CPU only')
    path, src = parent('p7503', RETRIEVAL)
    code = {p.name: digest(p) for p in CODE.iterdir() if p.is_file()}
    for key, h in src['code'].items():
        check(code[key] == h, 'Parent drift ' + key)
    sig, model = restore()
    check(sig == src['parent'], 'Teacher')
    sem, rows, _, views, split = load()
    raw, index, truth, _, key = target()
    eligible = np.setdiff1d(np.arange(index.shape[0]), rows['docid'])
    check(len(eligible) == 297265 - 3530 and len(truth) == 531, 'Corpus')
    np.testing.assert_array_equal(np.unique(np.concatenate([x[0] for x in truth])), np.sort(rows['docid']))
    with np.load(path / 'retrieval.npz', allow_pickle=False) as old:
        np.testing.assert_array_equal(model['fold'], split['fold'])
        for k in ('group', 'fold'):
            np.testing.assert_array_equal(split[k], old[k])
        arms, fits, errors = distill(raw.astype(float), sem, index, views, split, model, eligible, old)
        sha = {k: fingerprint([x.indptr, x.indices, x.data]) for k, x in arms.items()}
        check(sha['Mask'] == MASK and sha['Token'] == TOKEN,
              'Queries')
        costs = {k: budget(x, index)[1] for k, x in arms.items()}
        trained = time.monotonic()
        table, _ = replay(arms, index, truth, old)
    check(fingerprint([table['Mask']]) == TABLE, 'Control readout')
    groups = split['group']
    draws = np.random.default_rng(SEED).integers(243, size=(4096, 243))
    changes = {k: interval(table['Front'] - v, groups, draws) for k, v in table.items() if k != 'Front'}
    return dict(parent=RETRIEVAL, index=key, rows=len(truth), seed=SEED, groups=len(set(groups)),
                code=code, query_sha=sha, fits=fits, cost=costs, errors=errors, differences=changes,
                means={k: dict(zip(FIELDS, v.mean(0).tolist(), strict=True)) for k, v in table.items()},
                table_sha={k: fingerprint([v]) for k, v in table.items()}, summary=decide(changes, errors, costs),
                through_fit_seconds=trained - start, seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    with Path(__file__).open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        offline()
        print(json.dumps(experiment(), sort_keys=True, allow_nan=False))
