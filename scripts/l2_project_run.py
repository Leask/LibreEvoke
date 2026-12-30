"""Teacher-to-posting inverse problem on 48 existing JP FIT blocks."""

import argparse
import fcntl
import json
import os
import time
import traceback

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l11_metrics import cut
from l2_angle_parent import chunk, DENSE, DLOCK
from l2_bank_eval import lexical
from l2_budget import cost
from l2_metrics import describe, evaluate
from l2_probe_run import BUDGET, SOURCE, parent, read
from l2_project import background, compare, error, project, target
import l2_screen as base

FIT = 1536
TEACHER = '346d92fbb95810acbe66ea9f766295d70cec7bc855f40d6361a9c319143ddcec'
ARMS = ('background', 'permuted', 'privileged')


def teacher(sizes):
    rc = read(DENSE / 'receipt.json')
    check(not (DENSE / 'failure.json').exists() and digest(DENSE / 'lock.json') == DLOCK
          and read(DENSE / 'done.json')['receipt'] == digest(DENSE / 'receipt.json') == TEACHER,
          'Dense provenance')
    queries, titles, reference = [], [], []
    for i in range(0, FIT, 32):
        path = DENSE / f'vectors-{i:04d}.npz'
        reference.append(chunk(path, sizes[i:i + 32], int(sizes[:i].sum()), rc['files'][path.name]))
        with np.load(path, allow_pickle=False) as data:
            queries.append(data['q'])
            titles.append(data['d'])
    return np.vstack(queries), np.vstack(titles), np.concatenate(reference).astype(float)


def inputs():
    sha, info, cfg = parent()
    qs, docs, sizes, grades = base.panel('jp', FIT, cfg)
    n = len(docs)
    check(info['cap'] == 348 and n == 25865, 'Panel')
    with np.load(SOURCE / 'jp.npz', allow_pickle=False) as data:
        check(np.array_equal(grades, data['grade'][:n])
              and np.array_equal(sizes, data['length'][:FIT]), 'Labels')
    q = sparse.load_npz(BUDGET / 'jp-multi-q.npz')[:FIT]
    d = cut(sparse.load_npz(BUDGET / 'jp-multi-d.npz')[:n], 348)
    check(np.array_equal(cost(q, d), info['fit']['cost']['matched'])
          and (np.diff(q.indptr) == 64).all(), 'Frozen posting cost')
    sem, _ = describe(q, d, sizes)
    lex = np.load(BUDGET / 'jp-lexical.npy', allow_pickle=False)[:n]
    c = info['calibration']
    scale, alpha = c['scale']['matched'], c['alpha'] / c['scale']['lexical']
    z = sem.astype(float) / scale + c['alpha'] * lex / c['scale']['lexical']
    check(np.allclose(np.nanmean(evaluate(z, grades, sizes), axis=0),
                      info['fit']['metrics']['matched_mix'], atol=1.e-12, rtol=0.), 'Base score')
    lq, ld = lexical(docs, qs, docs)
    dq, dd, t = teacher(sizes)
    return sha, q, d, lq, ld, scale, alpha, z, dq, dd, t, lex, sem, grades, sizes


def run(out):
    sha, q, d, lq, ld, scale, alpha, z, dq, dd, t, lex, sem, grades, sizes = inputs()
    rng = np.random.default_rng(26002)
    layout = np.empty((FIT, 256), dtype=np.int32)
    weights = {k: np.empty((FIT, 64), dtype=np.float16) for k in ARMS}
    traces = {k: [] for k in (*ARMS, 'zero')}
    predictions = dict(zero=z, dense=t)
    predictions.update({k: np.empty_like(z) for k in ARMS})
    offsets = np.r_[0, sizes.cumsum()]
    dt, lt = (v.tocsc().T for v in (d, ld))
    for start in range(0, FIT, 32):
        end = start + 32
        raw = (q[start:end] @ dt).toarray()
        lexical_scores = (lq[start:end] @ lt).toarray()
        joint = raw.astype(float) / scale + alpha * lexical_scores
        for i in range(start, end):
            slot = i - start
            a, b = offsets[i:i + 2]
            check(np.allclose(lexical_scores[slot, a:b], lex[a:b], atol=1.e-12, rtol=0.),
                  'Held lexical score')
            ids = background(joint[slot], offsets[start], offsets[end])
            layout[i] = ids
            old = q[i:i + 1]
            v = old.data.astype(float)
            bank = joint[slot, ids]
            teach = np.einsum('ij,j->i', dd[ids], dq[i]).astype(float)
            r, y = target(bank, teach), target(z[a:b], t[a:b])
            x = d[ids][:, old.indices].toarray().astype(float) * v / scale
            held = d[a:b][:, old.indices].toarray().astype(float) * v / scale
            # Two FP32 nonnegative accumulations, both checked against the exact FP16 products.
            exact = (d[a:b][:, old.indices].toarray().astype(float) * v).sum(1)
            bound = 64 * 2. ** -24 / (1 - 64 * 2. ** -24)
            for accum in (sem[a:b], raw[slot, a:b]):
                check(np.all(np.abs(accum - exact) <= bound * exact), 'Held semantic score')
            shuffled = rng.permuted(r.reshape(16, 16), axis=1).ravel()
            solutions = dict(background=project(x, r, v), permuted=project(x, shuffled, v),
                             privileged=project(held, y, v), zero=v)
            for name, w in solutions.items():
                if name != 'zero':
                    weights[name][i] = w
                change = w / v - 1
                revised = z[a:b] + held @ change
                if name != 'zero':
                    predictions[name][a:b] = revised
                traces[name].append([error(bank + x @ change, bank, r),
                                     error(revised, z[a:b], y), int((v != w).sum())])
        if end % 256 == 0:
            print('projected', end)
    work = cost(q, d)
    for name, values in weights.items():
        new = q.copy()
        new.data[:] = values.ravel()
        check((new.data > 0).all() and np.array_equal(work, cost(new, d)), 'Changed work')
        updated, _ = describe(new, d, sizes)
        actual = z + (updated.astype(float) - sem.astype(float)) / scale
        check(np.all(np.abs(actual - predictions[name]) <=
                     2 * bound * (updated.astype(float) + sem.astype(float)) / scale + 1.e-12),
              'Difference replay')
        predictions[name] = actual
    with (out / 'audit.npz').open('xb') as stream:
        np.savez(stream, ids=layout, **predictions, **{'q_' + k: v for k, v in weights.items()},
                 **{'trace_' + k: v for k, v in traces.items()})
    stats = {k: np.mean(v, axis=0).tolist() for k, v in traces.items()}
    return dict(**compare(predictions, grades, sizes), parent=sha, teacher=TEACHER,
                work=work.tolist(), trace=stats, audit=digest(out / 'audit.npz'),
                code={p.name: digest(p) for p in base.CODE.iterdir() if p.is_file()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('evaluation')
    args = parser.parse_args()
    check(args.evaluation.isalnum()
          and os.environ.get('CUDA_VISIBLE_DEVICES') == '-1', 'CPU only')
    with (base.ROOT / 'gpu0.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out = base.ROOT / 'results' / args.evaluation
        out.mkdir()
        start = time.monotonic()
        try:
            report = run(out)
            base.save(out / 'receipt.json', dict(**report, elapsed=time.monotonic() - start))
            sig = digest(out / 'receipt.json')
            base.save(out / 'done.json', dict(receipt=sig))
            print(json.dumps(dict(checks=report['checks'], receipt=sig)))
        except BaseException:
            base.save(out / 'failure.json', dict(trace=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()
