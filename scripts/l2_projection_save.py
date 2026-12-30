"""Full retrieval under a query-side DF budget. No second stage."""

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
from l2_projection_budget import KEYS, budget, interval, outcome
from l2_projection_match import RETRIEVAL
from l2_projection_reduce import fingerprint, statistics, transform
from l2_teacher_panel import offline

SEED = 27901


def gate(cost, delta):
    cheaper = all(cost['Joint'][k] <= .9 * cost['Token'][k] for k in ('mean', 'p95'))
    keep = all(delta['Token'][k]['ci'][0] >= -.002 for k in ('ndcg', 'recall'))
    better = delta['Hybrid']['ndcg']['mean'] >= .005 and delta['Hybrid']['ndcg']['ci'][0] > 0.
    useful = all(delta[k]['ndcg']['ci'][0] > 0. for k in ('Mask', 'Diag'))
    return dict(cheaper=cheaper, retained=keep, improved=better, added_value=useful,
                advance=cheaper and keep and better and useful)


def replay(arms, index, truth, prior):
    docs = index.astype(float).T
    result = {k: [] for k in arms}
    errors = {k: [] for k in arms}
    for start in range(0, len(truth), 16):
        stop = min(start + 16, len(truth))
        full = (arms['Token'][start:stop] @ docs).toarray()
        for k, q in arms.items():
            row = full if k == 'Token' else (q[start:stop] @ docs).toarray()
            check(np.all(np.isfinite(row)) and np.all(row >= 0.), 'Score')
            errors[k].extend((row - full).var(axis=1))
            for i in range(start, stop):
                result[k].append(outcome(row[i - start], truth[i], i < 32))
        if stop in (32, 256, len(truth)):
            for k in ('Hybrid', 'Token'):
                np.testing.assert_allclose(np.stack(result[k]), prior[k][:stop, :4], atol=1.e-12, rtol=0.)
    return {k: np.stack(rows) for k, rows in result.items()}, {k: float(np.mean(v)) for k, v in errors.items()}


def experiment():
    start = time.monotonic()
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '-1', 'CPU only')
    path, src = parent('p7503', RETRIEVAL)
    code = {p.name: digest(p) for p in CODE.iterdir() if p.is_file()}
    for k, h in src['code'].items():
        check(code[k] == h, 'Source drift ' + k)
    raw, index, truth, _, key = target()
    q = raw.astype(float)
    visits, base = budget(q, index)
    check(index.shape[0] == 297265 and base['postings'] == 70681355 and len(truth) == 531, 'Identity')
    np.testing.assert_array_equal(np.add.reduceat(q.indices < KEYS, q.indptr[:-1]), np.full(531, 64))
    before = time.monotonic()
    stats = statistics(index[:, :KEYS])
    built = time.monotonic()
    with np.load(path / 'retrieval.npz', allow_pickle=False) as prior:
        groups = prior['group']
        np.testing.assert_array_equal(np.unique(groups), np.arange(243))
        np.testing.assert_array_equal(visits, prior['work_Token'])
        token = q.copy()
        token.data[token.indices < KEYS] *= 1. + prior['shift_Token'].ravel()
        df = np.diff(index.indptr).astype('i8')
        begin = time.monotonic()
        masked, clip = transform(token, df, stats, visits)
        transformed = time.monotonic()
        arms = dict(Hybrid=q, Token=token, **masked)
        costs, query = {}, {}
        for k, x in arms.items():
            check(np.isfinite(x.data).all() and np.all(x.data > 0.) and x.has_canonical_format, 'Query')
            check((x[:, KEYS:] != q[:, KEYS:]).nnz == 0, 'Lexical')
            work = budget(x, index)[0]
            check((work <= visits).all(), 'Work')
            costs[k] = dict(mean=float(work.mean()), p95=float(np.quantile(work, .95)),
                            kept=float(x[:, :KEYS].nnz / len(truth)), shortfall=int((work * 10 > visits * 9).sum()))
            query[k] = fingerprint((x.indptr, x.indices, x.data))
        table, distortion = replay(arms, index, truth, prior)
    draws = np.random.default_rng(SEED).integers(243, size=(4096, 243))
    pairs = {k: interval(table['Joint'] - v, groups, draws) for k, v in table.items() if k != 'Joint'}
    pairs['RefitMinusDiag'] = interval(table['Refit'] - table['Diag'], groups, draws)
    return dict(parent=RETRIEVAL, index=key, rows=len(truth), groups=len(set(groups)), seed=SEED, code=code,
                metadata=dict(size=sum(x.nbytes for x in stats), sha=fingerprint(stats), seconds=built - before),
                query_sha=query, table_sha={k: fingerprint((v,)) for k, v in table.items()}, cost=costs,
                means={k: dict(zip(FIELDS, v.mean(0).tolist(), strict=True)) for k, v in table.items()},
                clipped=dict(zip(('Joint', 'Refit'), (clip < 1.).sum(0).tolist(), strict=True)),
                summary=gate(costs, pairs), differences=pairs, distortion=distortion,
                transform_seconds=transformed - begin, seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    with Path(__file__).open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        offline()
        print(json.dumps(experiment(), sort_keys=True, allow_nan=False))
