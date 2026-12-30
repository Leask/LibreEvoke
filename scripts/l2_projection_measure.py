"""One pinned, paired, exact layout comparison on exposed source queries."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import tempfile
import time

import numpy as np

from l1_encode import check, digest
from l2_fiqa_run import CODE, ROOT, parent
from l2_guard_eval import FIELDS, target
from l2_projection_budget import KEYS, budget, outcome
from l2_projection_match import RETRIEVAL
from l2_projection_mixed import ARMS, execute, layouts, native
from l2_teacher_panel import offline
from l2_tile_audit import FLAGS, WIDTH, payload

SEED = 27801
PINS = {
    'l2_tile.cc': 'b717894ed8cdd5edfdf2006dd921c59e335b6709caed131f74846d7949d238f6',
    'l2_tile_audit.py': '5f6edddb7722e8ddb9881369063848c92bbafc8969cc0782facd80e10ff8bdc2',
}


def timing(ns, group, draws=4096):
    ms = ns.astype(float) / 1.e6
    check(ms.shape == (3, len(group)) and np.all(ms > 0.), 'Timing')
    clusters, idx = np.unique(group, return_inverse=True)
    c = len(clusters)
    rng = np.random.default_rng(SEED)
    samples = []
    for pick in rng.integers(c, size=(draws, c)):
        # Keep all questions of a selected component together, including repeats.
        x = np.repeat(ms, np.bincount(pick, minlength=c)[idx], axis=1)
        samples.append(np.stack((x.mean(1), np.quantile(x, .95, axis=1)), axis=1))
    samples = np.asarray(samples)
    center = np.stack((ms.mean(1), np.quantile(ms, .95, axis=1)), axis=1)
    result, intervals = {}, {}
    for i, arm in enumerate(ARMS):
        result[arm] = dict(mean=center[i, 0], p50=np.median(ms[i]), p95=center[i, 1])
        if i == 2:
            continue
        low, high = np.quantile(samples[:, 2] / samples[:, i], [.025, .975], axis=0)
        intervals[arm] = {k: [center[2, j] / center[i, j], low[j], high[j]]
                          for j, k in enumerate(('mean', 'p95'))}
    return result, intervals


def gate(sizes, ratios):
    size = sizes['Mixed']['size']
    footprint = size * 10 <= sizes['Tile16']['size'] * 9 and size * 4 <= sizes['Heap']['size'] * 3
    upper = {arm: float(max(x['mean'][2], x['p95'][2])) for arm, x in ratios.items()}
    stable = max(upper.values()) <= 1.05
    return dict(footprint=footprint, stable=stable, pass_both=footprint and stable,
                faster={k: v < 1. for k, v in upper.items()})


def stable_reference(index, terms, weights, scores, order):
    ref = np.zeros(index.shape[0])
    for k, w in zip(terms, weights, strict=True):
        lo, hi = index.indptr[k:k + 2]
        ref[index.indices[lo:hi]] += float(w) * index.data[lo:hi].astype(float)
    np.testing.assert_allclose(scores, ref, rtol=2.e-5, atol=1.e-5)
    np.testing.assert_array_equal(order, np.argsort(-scores, kind='stable')[:100])
    return float(np.abs(scores - ref).max())


def replay(engine, data, q, index, truth):
    n = index.shape[0]
    work = np.empty(np.diff(q.indptr).max(), 'i4'), np.empty(n, 'f4'), np.empty(100, 'i4')
    _, scores, order = work

    def score(i, arm):
        a, b = q.indptr[i:i + 2]
        terms, weights = q.indices[a:b], q.data[a:b]
        delta = execute(engine, arm, n, terms, weights, data[arm], work)
        return delta, terms, weights

    for i in range(16):
        for arm in range(3):
            score(i, arm)
    times = np.zeros((3, len(truth)), dtype='i8')
    labels, fingerprints = [], []
    error = 0.
    for turn in range(3):
        for i, gold in enumerate(truth):
            arm = (i + turn) % 3
            times[arm, i], keys, weights = score(i, arm)
            h = hashlib.sha256(scores)
            h.update(order)
            if turn == 0:
                check(np.all(np.isfinite(scores)), 'Score')
                fingerprints.append(h.digest())
                if i < 32:
                    error = max(error, stable_reference(index, keys, weights, scores, order))
                labels.append(outcome(scores.astype(float), gold, i < 32))
            else:
                check(h.digest() == fingerprints[i], f'Score or ranking drift: {arm} {i}')
    return times, np.stack(labels), hashlib.sha256(b''.join(fingerprints)).hexdigest(), error


def experiment(tmp):
    start = time.monotonic()
    folder, source = parent('p7503', RETRIEVAL)
    check(source['summary']['advance'], 'Source')
    code = {p.name: digest(p) for p in CODE.iterdir() if p.is_file()}
    for k, h in {**source['code'], **PINS}.items():
        check(code[k] == h, 'Source drift ' + k)
    q, index, truth, _, key = target()
    check(index.shape == (297265, 682185) and index.nnz == 70681355, 'Index identity')
    np.testing.assert_array_equal(np.add.reduceat(q.indices < KEYS, q.indptr[:-1]), np.full(531, 64))
    with np.load(folder / 'retrieval.npz', allow_pickle=False) as z:
        groups, previous = z['group'], z['Token'][:, :4]
        check(len(set(groups)) == 243 and len(truth) == 531, 'Cohort')
        mask = q.indices < KEYS
        q.data[mask] = (q.data[mask].astype(float) * (1. + z['shift_Token'].ravel())).astype('f4')
        visits, cost = budget(q, index)
        np.testing.assert_array_equal(z['work_Token'], visits)
    engine = native(tmp)
    data = layouts(q, index)
    sizes = {k: payload(tmp, k, row) for k, row in zip(ARMS, data, strict=True)}
    times, table, score_sha, error = replay(engine, data, q, index, truth)
    ms, ratios = timing(times, groups)
    compare = {}
    for k, x, y in zip(FIELDS, table.T, previous.T, strict=True):
        compare[k] = dict(mean=x.mean(), original=y.mean(), max_abs=float(abs(x - y).max()),
                          changed=int((abs(x - y) > 1.e-12).sum()))
    return dict(parent=RETRIEVAL, index=key, code=code, rows=len(truth), groups=len(set(groups)),
                seed=SEED, cpu=sorted(os.sched_getaffinity(0)), width=WIDTH, flags=FLAGS,
                compiler=subprocess.check_output(['g++', '-dumpfullversion'], text=True).strip(),
                score_order_sha=score_sha, reference_max_abs=error, metrics=compare,
                timing_sha=hashlib.sha256(times).hexdigest(), order=ARMS, times_ns=times.tolist(),
                tiles=(index.shape[0] + WIDTH - 1) // WIDTH, hot_keys=int((data[2][1] >= 0).sum()),
                global_keys=int((data[2][1] < 0).sum()), global_postings=len(data[2][5]),
                cost=cost, sizes=sizes, ms=ms, ratios=ratios, summary=gate(sizes, ratios),
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, seconds=time.monotonic() - start)


if __name__ == '__main__':
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '-1', 'CPU only')
    check({'avx2', 'f16c', 'fma'} <= set(Path('/proc/cpuinfo').read_text().split()), 'CPU capabilities')
    check(15 in os.sched_getaffinity(0), 'CPU affinity')
    os.sched_setaffinity(0, {15})
    with Path(__file__).open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        offline()
        with tempfile.TemporaryDirectory(dir=ROOT / 'tmp', prefix='layout78-') as d:
            print(json.dumps(experiment(Path(d)), sort_keys=True, allow_nan=False))
