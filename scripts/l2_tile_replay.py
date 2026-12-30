"""Nonadjacent one-thread cost replay with optional absolute 16-bit control."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l11_metrics import cut
from l2_fiqa_run import CODE, ROOT, parent, save
import l2_tile_audit as kernel

SOURCE = '967b5c187bec464eef9725e3354786f53e526990352a10145febed32b4efc3e4'
FIT = 'f367bf7fbc00aae1aa1ecb3b4e7d54841db53f773b5aa96d92a9ffeff3ce61a0'
SHORT = 'Direct16'
PINS = {
    'l2_tile_audit.py': '5f6edddb7722e8ddb9881369063848c92bbafc8969cc0782facd80e10ff8bdc2',
    'l2_measure.cc': '47a47c0157bad25bd660c74557d4a94c599b425fdc6b64a6807b1bc61878a2f3',
    'l2_tile.cc': 'b717894ed8cdd5edfdf2006dd921c59e335b6709caed131f74846d7949d238f6',
}


def small_input():
    path, _ = parent('f3901', SOURCE)
    bank, receipt = parent('m3901', FIT)
    check(receipt['source'] == SOURCE, 'Source')
    with np.load(bank / 'fit.npz', allow_pickle=False) as z:
        ids = z['ids']
    check(ids.shape == (3096,) and ids[0] >= 0 and ids[-1] < 4096 and np.all(np.diff(ids) > 0), 'Fit')
    q, lq = [sparse.load_npz(path / f'{k}.npz')[ids] for k in ('q', 'lq')]
    d = cut(sparse.load_npz(path / 'd.npz'), 192)
    ld = sparse.load_npz(path / 'ld.npz')
    base = sparse.hstack([d, ld], format='csc')
    queries = sparse.hstack([q, lq.astype(float) * receipt['alpha']], format='csr', dtype='f4')
    check(base.shape[0] == 57600 and base.nnz * 6 + base.indptr.nbytes == 95842552, 'FiQA layout')
    return queries, base


def setup(folder, q, base, direct):
    layouts, sizes = kernel.prepare(folder, q, base)
    names = kernel.NAMES
    if direct:
        check(base.shape[0] <= 65536, 'Local ID overflow')
        columns = base.indptr, base.indices.astype('u2'), layouts[0][-1]
        np.testing.assert_array_equal(columns[1], base.indices)
        sizes[SHORT] = kernel.payload(folder, SHORT, columns)
        layouts += (columns,)
        names += (SHORT,)
    return names, layouts, sizes


def calls(engine, n, keys, weights, layout, arm, scores, order):
    flat, full, short = engine
    tail = len(keys), keys, weights, *layout, scores, order
    if arm == 0:
        return flat(n, weights, layout[2], *tail)
    fn = full if arm in (1, 2) else short
    return fn(n, n if arm in (1, 4) else kernel.WIDTH, *tail)


def reference(base, keys, weights, scores, order):
    truth = np.zeros(len(scores))
    for k, w in zip(keys, weights, strict=True):
        lo, hi = base.indptr[k:k + 2]
        truth[base.indices[lo:hi]] += float(w) * base.data[lo:hi].astype(float)
    np.testing.assert_allclose(scores, truth, rtol=2.e-5, atol=1.e-5)
    np.testing.assert_array_equal(order[:100], np.argsort(-scores, kind='stable')[:100])
    return float(abs(scores - truth).max())


def sweeps(engine, base, q, layouts, verbose=False):
    n, m, arms = base.shape[0], q.shape[0], len(layouts)
    scores, order = np.zeros(n, 'f4'), np.zeros(n, 'i4')
    trace = [None] * m
    ns = np.zeros((arms, m), 'i8')
    visits = np.asarray(q.astype(bool).astype('i8') @ np.diff(base.indptr).astype('i8')).ravel()
    maximum = 0.
    for s in range(-1, arms):
        for i in range(m if s >= 0 else min(16, m)):
            start, end = q.indptr[i:i + 2]
            args = q.indices[start:end], q.data[start:end]
            if s < 0:
                for a, layout in enumerate(layouts):
                    calls(engine, n, *args, layout, a, scores, order)
                continue
            a = (s + i) % arms
            check(ns[a, i] == 0, 'Repeated arm')
            ns[a, i] = calls(engine, n, *args, layouts[a], a, scores, order)
            check(ns[a, i] > 0 and np.isfinite(scores).all(), 'Duration / score')
            h = hashlib.sha256(scores)
            h.update(order[:100])
            if s == 0:
                trace[i] = h.digest()
                if i < 32:
                    maximum = max(maximum, reference(base, *args, scores, order))
            else:
                check(h.digest() == trace[i], 'Score or ranking mismatch')
        if s >= 0 and verbose:
            print('Verified pass', s + 1, flush=True)
    check(ns.min() > 0, 'Timing coverage')
    return ns, visits, dict(rows=m, checked_scores=m * n, total_visits=int(visits.sum()),
                            fingerprint=hashlib.sha256(b''.join(trace)).hexdigest(), max_abs_error=maximum)


def categories(names, ns, sizes, seed, draws=4096):
    data = ns * 1.e-6
    means = data.mean(1)
    p50, p95 = np.quantile(data, [.5, .95], axis=1)
    arms = {k: dict(**sizes[k], mean=float(means[i]), p50=float(p50[i]), p95=float(p95[i]))
            for i, k in enumerate(names)}
    rng = np.random.default_rng(seed)
    samples = []
    for a in range(0, draws, 64):
        ix = rng.integers(data.shape[1], size=(min(64, draws - a), data.shape[1]))
        block = data[:, ix]
        samples.append(np.stack([block.mean(2), np.quantile(block, .95, axis=2)], axis=-1))
    samples = np.concatenate(samples, axis=1)
    ratios, gates = {}, {}
    for i, k in enumerate(names[3:], 3):
        ratios[k] = {}
        for j, ctrl in enumerate(names):
            if i == j:
                continue
            ci = np.quantile(samples[i] / samples[j], [.025, .975], axis=0)
            ratios[k][ctrl] = {t: dict(ratio=arms[k][t] / arms[ctrl][t], ci=ci[:, p].tolist())
                               for p, t in enumerate(('mean', 'p95'))}
        gates[k] = arms[k]['size'] <= .75 * arms['Flat']['size'] and all(
            item['ci'][1] <= 1. for ctrl in names[:2] for item in ratios[k][ctrl].values())
    return dict(arms=arms, ratios=ratios, gates=gates)


def audit(name, code, loader, stage, source, parent_sha, seed, direct):
    start = time.monotonic()
    check(15 in os.sched_getaffinity(0), 'CPU')
    os.sched_setaffinity(0, {15})
    cpu = Path('/proc/cpuinfo').read_text().split('\n\n', 1)[0]
    check({'avx2', 'fma', 'f16c'} <= set(cpu.split()), 'Unsupported CPU')
    with tempfile.TemporaryDirectory(prefix='replay-') as tmp:
        folder = Path(tmp)
        native = kernel.native(folder)
        queries, base = loader()
        names, layouts, sizes = setup(folder, queries, base, direct)
        print('Verified layout', base.shape, base.nnz, flush=True)
        ns, visits, checks = sweeps(native, base, queries, layouts, verbose=True)
    result = categories(names, ns, sizes, seed)
    times = ROOT / 'logs' / (name + '-times.npz')
    with times.open('xb') as f:
        np.savez(f, elapsed_ns=ns, visits=visits)
    return dict(run=name, stage=stage, code=code, checks=checks, times=digest(times), seed=seed,
                source=source, parent=parent_sha, seconds=time.monotonic() - start,
                cpu=next(l.split(':')[-1].strip() for l in cpu.splitlines() if l.startswith('model name')),
                pin=15, compiler=subprocess.check_output(['g++', '-dumpfullversion'], text=True).strip(),
                flags=kernel.FLAGS, width=kernel.WIDTH, tiles=(base.shape[0] + kernel.WIDTH - 1) // kernel.WIDTH,
                keys=base.shape[1], postings=base.nnz, mean_visits=float(visits.mean()),
                p95_visits=float(np.quantile(visits, .95)), **result)


def launch(loader, stage, source, parent_sha, seed, direct):
    name, = sys.argv[1:]
    check(name == CODE.name and name.isalnum() and os.environ['CUDA_VISIBLE_DEVICES'] == '-1', 'CPU binding')
    check(Path(tempfile.gettempdir()).resolve() == (ROOT / 'tmp').resolve(), 'Temp')
    code = {p.name: digest(p) for p in CODE.iterdir() if p.is_file()}
    check(all(code[k] == h for k, h in PINS.items()), 'Kernel drift')
    with (ROOT / 'results/j6403/receipt.json').open('rb') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            with socket.create_connection(('100.116.110.26', 8008), 1.5):
                raise RuntimeError('ClearML reachable: configure first')
        except OSError:
            print('ClearML unavailable; local record', flush=True)
        log = ROOT / 'logs' / name
        check(not log.with_suffix('.json').exists(), 'Prior audit')
        save(log.with_suffix('.lock'), dict(code=code, source=source, parent=parent_sha))
        result = audit(name, code, loader, stage, source, parent_sha, seed, direct)
        result['lock'] = digest(log.with_suffix('.lock'))
        print('Verified receipt', save(log.with_suffix('.json'), result), flush=True)


if __name__ == '__main__':
    launch(small_input, 'L2.67b-fit-cpu', SOURCE, FIT, 26702, True)
