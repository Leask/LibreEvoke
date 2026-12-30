"""Measure only score accumulation and top-100 on warm, pre-encoded rows."""

import ctypes
import json
import os
from pathlib import Path
import platform
import subprocess

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l2_fiqa import source
from l2_fiqa_run import CODE, OLD, parent, run
from l2_fitdense import dense_metric, documents
from l2_frontier import ROUTE
from l2_keepprice import feature_set, select
from l2_keepprice_run import MARGINAL
from l2_marginal import metric
from l2_marginal_run import SOURCE, inputs

ARMS = ('Rounded', 'Anchor', 'Q64', 'All')


def compile_engine(out):
    cpus = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpus[-1]})
    cpu = Path('/proc/cpuinfo').read_text().split('\n\n', 1)[0].splitlines()
    details = {k.strip(): v.strip() for k, v in (x.split(':', 1) for x in cpu if ':' in x)}
    check(platform.machine() == 'x86_64' and {'avx2', 'fma', 'f16c'} <= set(details['flags'].split()),
          'Native path unsupported')
    switches = '-std=c++17 -O3 -Wall -Wextra -Werror -mavx2 -mf16c -mfma -shared -fPIC'.split()
    lib = out / 'engine.so'
    subprocess.run(['g++', *switches, str(CODE / 'l2_measure.cc'), '-o', str(lib)], check=True)
    meta = dict(core=cpus[-1], model=details['model name'], flags=switches,
                compiler=subprocess.check_output(['g++', '-dumpfullversion'], text=True).strip())
    return lib, meta


def native(lib):
    ptr = np.ctypeslib.ndpointer

    def f(t):
        return ptr(dtype=t, flags=('C_CONTIGUOUS', 'ALIGNED'))

    i, fp, half = f(np.int32), f(np.float32), f(np.float16)
    fn = ctypes.CDLL(str(lib)).measure
    fn.argtypes = [ctypes.c_int, fp, half, ctypes.c_int, i, fp, i, i, half, fp, i]
    fn.restype = ctypes.c_int64
    return fn


def prepare(d, ld, q, lq, items, alpha):
    anchor = q.astype(float)
    anchor.data *= np.concatenate([select(t, 'SemanticCap')[:t[3]] for t in items])
    anchor.eliminate_zeros()
    words = alpha * lq.astype(float)
    base = sparse.hstack([d, ld], format='csc')
    zero = sparse.csr_matrix(lq.shape)
    queries = [sparse.hstack([a, b], format='csr', dtype=np.float32) for a, b in
               ((anchor, zero), (q, zero), (anchor, words))]
    for x in [base, *queries]:
        x.check_format(full_check=True)
        check(x.has_canonical_format and np.isfinite(x.data).all() and (x.data > 0).all()
              and x.indices.dtype == x.indptr.dtype == np.int32
              and x.data.dtype == np.float32, 'Sparse input')
    check(base.shape[0] == 57600 and all(x.shape == (3096, base.shape[1]) for x in queries), 'Shapes')
    check(all(x.nnz < 2 ** 31 for x in [base, *queries]), '32-bit bound')
    return base, queries


def verify(x, order, ref):
    check(np.isfinite(x).all() and len(order) == 100 and len(np.unique(order)) == 100
          and order.min() >= 0 and order.max() < len(x), 'Ranking')
    v = x[order]
    check(np.all((v[:-1] > v[1:]) | ((v[:-1] == v[1:]) & (order[:-1] < order[1:]))), 'Ordering')
    check(np.count_nonzero(x > v[-1]) == np.count_nonzero(v > v[-1])
          and np.count_nonzero(x[:order[-1]] == v[-1]) == np.count_nonzero(v[:-1] == v[-1]),
          'Top 100')
    error = np.abs(x - ref)
    check((error <= 1.e-5 + 2.e-5 * np.abs(ref)).all(), 'Reference')
    return float(error.max())


def benchmark(fn, q, doc, base, queries, gold):
    n = len(gold)
    check(n == 3096 and q.shape == (n, 1024) and doc.shape == (57600, 1024)
          and q.dtype == np.float32 and doc.dtype == np.float16
          and np.isfinite(q).all() and np.isfinite(doc).all(), 'Dense input')
    values = base.data.astype(np.float16)
    check(np.array_equal(values, base.data), 'FP16 storage')
    check(all(x.shape[0] == n for x in queries) and len(queries) == 3, 'Queries')
    times = np.zeros((n, 4), dtype=np.int64)
    metrics = np.zeros((n, 4, 2))
    errors = np.zeros(4)
    scores = np.empty((32, 4, len(doc)), dtype=np.float32)
    order = np.empty((32, 4, len(doc)), dtype=np.int32)
    scores.fill(0.)
    order.fill(0)
    dense = doc.astype(float)

    def step(i, j):
        for k in (np.arange(4) + i) % 4:
            v = queries[max(0, k - 1)]
            s, t = v.indptr[i:i + 2]
            times[i, k] = fn(len(doc), q[i], doc, int(t - s) if k else -1,
                             v.indices[s:t], v.data[s:t], base.indptr, base.indices,
                             values, scores[j, k], order[j, k])

    for i in range(16):
        step(i, i)
    for lo in range(0, n, 32):
        sl = slice(lo, min(lo + 32, n))
        for j, i in enumerate(range(sl.start, sl.stop)):
            step(i, j)
        for k in range(4):
            ref = (q[sl].astype(float) @ dense.T if not k else
                   (queries[k - 1][sl].astype(float) @ base.T).toarray())
            for j, expected in enumerate(ref):
                x, top = scores[j, k], order[j, k, :100]
                errors[k] = max(errors[k], verify(x, top, expected))
                pos = gold[lo + j]
                metrics[lo + j, k] = metric(x, pos)[0, :2] if k else dense_metric(x, pos)
        if sl.stop in (32, 256, 1024, 2048, n):
            print('Verified', sl.stop, flush=True)
    check(np.min(times) > 0, 'Clock')
    return times, metrics, errors


def experiment(out):
    lib, meta = compile_engine(out)
    dense = json.loads((CODE / 'l2_measure_pin.json').read_text())['dense']
    folder, receipt = parent('d4301', dense)
    _, m = parent('m3901', MARGINAL)
    check(receipt['source'] == m['source'] == SOURCE and receipt['route'] == ROUTE, 'Provenance')
    q, _, d, lq, ld, win, roles, ids, _ = inputs()
    _, _, _, _, held, changed, new = source(OLD)
    items = feature_set(q, d, lq, ld, win, m['alpha'], ids)
    base, queries = prepare(d, ld, q[ids], lq[ids], items, m['alpha'])
    with np.load(folder / 'fit.npz', allow_pickle=False) as z:
        check(np.array_equal(ids, z['ids']) and np.array_equal(ids, np.flatnonzero(~held)), 'FIT')
        raw = np.ascontiguousarray(z['q'])
        reference = np.stack([z[k] for k in ARMS], axis=1)
    doc = np.ascontiguousarray(documents(changed, new), dtype=np.float16)
    gold = [roles['positives'][i] for i in ids]
    times, metrics, errors = benchmark(native(lib), raw, doc, base, queries, gold)
    delta = metrics - reference
    check(np.max(np.abs(delta.mean(axis=0))) <= .001, 'Quality drift')
    sizes = [doc.nbytes] + [6 * x.nnz + x.indptr.nbytes for x in (d, d, base)]
    df = np.diff(base.indptr)
    table = {}
    for k, label in enumerate(ARMS):
        us = times[:, k] / 1.e3
        table[label] = dict(mean_us=float(us.mean()), p50_p95_us=np.percentile(us, [50, 95]).tolist(),
                            faster_fraction=float(np.mean(us < times[:, 0] / 1.e3)), index_bytes=sizes[k],
                            ndcg_recall=metrics[:, k].mean(0).tolist(), drift=delta[:, k].mean(0).tolist(),
                            changes=int(np.any(np.abs(delta[:, k]) > 1.e-8, axis=1).sum()),
                            max_error=float(errors[k]))
        if k:
            x = queries[k - 1]
            work = np.add.reduceat(df[x.indices].astype(np.int64), x.indptr[:-1])
            table[label].update(visits=float(work.mean()), p95=float(np.percentile(work, 95)))
    path = out / 'timings.npz'
    with path.open('xb') as f:
        np.savez(f, ids=ids, ns=times, arms=ARMS, metrics=metrics)
    return dict(dense=dense, machine=meta, table=table, files={p.name: digest(p) for p in (path, lib)},
                summary=dict(queries=len(ids), documents=len(doc), ordered=True))


if __name__ == '__main__':
    run('L2.43b-retrieval', experiment)
