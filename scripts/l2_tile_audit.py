"""CPU-only storage and query controls. No labels, model loading or CUDA."""

import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import tempfile
import time

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l2_fiqa_run import CODE, ROOT, parent, save

SOURCE = 'fca32af4f00dc1c0326ba07e8cb54b64c0ecf9aacc469ea7c1ea4037b03c9b31'
HYBRID = '8e5cfb351cdb4c7ee756fe35d0dc1e3ea6f793b5a1609a234d823f2457ea2409'
WIDTH = 16384
NAMES = ('Flat', 'Heap', 'Tile32', 'Tile16')
SEED = 26701
FLAGS = '-std=c++17 -O3 -Wall -Wextra -Werror -mavx2 -mf16c -mfma -shared -fPIC'.split()


def inputs():
    root, enc = parent('j6402', SOURCE)
    lex, fit = parent('j6403', HYBRID)
    check(fit['parent'] == SOURCE and fit['summary']['questions'] == 1455, 'Lineage')

    def shards(role, n):
        rows, total = [], 0
        for name in sorted(enc['files']):
            if not name.startswith(role + '-'):
                continue
            with np.load(root / name, allow_pickle=False) as data:
                shape = tuple(data['shape'])
                check(int(data['start']) == total and shape[1] == 32768, 'Shard')
                x = sparse.csr_matrix((data['data'].astype('f4'), data['indices'], data['indptr']), shape=shape)
            rows.append(x[:n - total])
            total += rows[-1].shape[0]
            if total == n:
                break
        check(total == n, 'Incomplete')
        return sparse.vstack(rows, format='csr')

    sem = shards('document', 403666)
    word = sparse.load_npz(lex / 'ld.npz')
    base = sparse.hstack([sem, word], format='csc')
    del sem, word
    lq = sparse.load_npz(lex / 'lq.npz')[:1455].astype(float)
    q = sparse.hstack([shards('query', 1455), lq * fit['summary']['alpha']], format='csr', dtype='f4')
    check(base.shape == (403666, 219606) and base.nnz == 84603646, 'Benchmark identity')
    return q, base


def directory(base):
    """One (T+1)-offset row per key; no redundant flat directory at query time."""
    n, v = base.shape
    tiles = (n + WIDTH - 1) // WIDTH
    check(1 < tiles and v * (tiles + 1) < 2 ** 31, 'Tile capacity')
    offsets = np.empty((v, tiles + 1), dtype='i4')
    boundaries = np.arange(tiles, dtype='i4') * WIDTH
    for k, (lo, hi) in enumerate(zip(base.indptr[:-1], base.indptr[1:], strict=True)):
        offsets[k, :-1] = lo + np.searchsorted(base.indices[lo:hi], boundaries)
        offsets[k, -1] = hi
    np.testing.assert_array_equal(offsets[:, 0], base.indptr[:-1])
    np.testing.assert_array_equal(offsets[:, -1], base.indptr[1:])
    check((np.diff(offsets, axis=1) >= 0).all(), 'Tile order')
    local = np.empty(base.nnz, dtype='u2')
    for first in range(0, v, 1024):
        a = offsets[first:first + 1024]
        start, end = a[0, 0], a[-1, -1]
        ids = base.indices[start:end]
        local[start:end] = ids % WIDTH
        pages = np.repeat(np.tile(boundaries, len(a)), np.diff(a, axis=1).ravel())
        check(np.array_equal(local[start:end] + pages, ids), 'Tile identity')
    return offsets.ravel(), local


def native(tmp):
    target = tmp / 'bench.so'
    subprocess.run(['g++', *FLAGS, str(CODE / 'l2_measure.cc'), str(CODE / 'l2_tile.cc'),
                    '-o', str(target)], check=True)
    library = ctypes.CDLL(str(target))

    def vec(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype, ndim=1, flags=('C_CONTIGUOUS', 'ALIGNED'))

    i, h, f = vec('i4'), vec('f2'), vec('f4')
    integer = ctypes.c_int
    flat, full, short = library.measure, library.absolute_tile, library.local_tile
    flat.argtypes = [integer, f, h, integer, i, f, i, i, h, f, i]
    for fn, doc in [(full, i), (short, vec('u2'))]:
        fn.argtypes = [integer, integer, integer, i, f, i, doc, h, f, i]
    for fn in (flat, full, short):
        fn.restype = ctypes.c_int64
    return flat, full, short


def check_sparse(q, base):
    check(q.format == 'csr' and base.format == 'csc' and q.shape[1] == base.shape[1], 'Layout')
    check(0 < q.shape[0] and WIDTH < base.shape[0] < 2 ** 31, 'Corpus')
    for x in (q, base):
        x.check_format(full_check=True)
        check(x.has_canonical_format and x.data.dtype == np.float32 and x.nnz < 2 ** 31
              and x.indices.dtype == x.indptr.dtype == np.int32 and np.isfinite(x.data).all()
              and (x.data > 0.).all(), 'Sparse input')
    check(np.array_equal(base.data, base.data.astype('f2')), 'Impact rounding')


def payload(tmp, name, arrays):
    path = tmp / name
    with path.open('xb') as f:
        for x in arrays:
            x.tofile(f)
    size = path.stat().st_size
    check(size == sum(x.nbytes for x in arrays), 'Serialization')
    return dict(size=size, digest=digest(path))


def prepare(tmp, q, base):
    check_sparse(q, base)
    ptr, loc = directory(base)
    impact = base.data.astype('f2')
    old = base.indptr, base.indices, impact
    tiled = ptr, base.indices, impact
    small = ptr, loc, impact
    layouts = old, old, tiled, small
    actual = [payload(tmp, name, layouts[i]) for i, name in enumerate(NAMES) if i != 1]
    sizes = dict(zip(NAMES, (actual[0], *actual), strict=True))
    return layouts, sizes


def summaries(ns, sizes, work, active, tiles, draws=4096):
    data = ns.astype('f8') / 1.e6
    check(data.shape == (len(NAMES), len(work)) and (data > 0.).all(), 'Durations')
    arms, comparisons = {}, {}
    for j, name in enumerate(NAMES):
        ms = data[j]
        traffic = work * (4 if name == 'Tile16' else 6) + active * (4 * (tiles + 1) if j > 1 else 8)
        arms[name] = dict(mean=float(ms.mean()), p50=float(np.median(ms)), p95=float(np.quantile(ms, .95)),
                          logical_bytes=float(traffic.mean()), **sizes[name])
    rng = np.random.default_rng(SEED)
    samples = []
    for a in range(0, draws, 128):
        ix = rng.integers(data.shape[1], size=(min(128, draws - a), data.shape[1]))
        z = data[:, ix]
        samples.append(np.stack([z.mean(2), np.quantile(z, .95, axis=2)], axis=-1))
    stats = np.concatenate(samples, axis=1)
    for j, name in enumerate(NAMES[:-1]):
        ratios = stats[-1] / stats[j]
        ci = np.quantile(ratios, [.025, .975], axis=0)
        comparisons[name] = {k: dict(ratio=arms['Tile16'][k] / arms[name][k], ci=ci[:, i].tolist())
                             for i, k in enumerate(('mean', 'p95'))}

    def upper(name):
        return max(x['ci'][1] for x in comparisons[name].values())

    fraction = sizes['Tile16']['size'] / sizes['Flat']['size']
    return dict(arms=arms, ratios=comparisons, fraction=fraction,
                cost_gate=fraction <= .75 and max(upper('Flat'), upper('Heap')) <= 1.,
                speed_from_ids=upper('Tile32') < 1., mean_visits=float(work.mean()),
                p95_visits=float(np.quantile(work, .95)))


def trial(q, base, layouts, engine, verbose=False):
    flat, full, short = engine
    n = base.shape[0]
    scores = np.empty((4, n), 'f4')
    order = np.empty((4, n), 'i4')
    ns = np.empty((4, q.shape[0]), 'i8')
    scores.fill(0.)
    order.fill(0)
    columns = np.diff(base.indptr)
    visits = np.zeros(q.shape[0], 'i8')
    maximum = 0.
    trace = hashlib.sha256()
    for step in range(-min(16, len(visits)), len(visits)):
        row = step if step >= 0 else -1 - step
        a, b = q.indptr[row:row + 2]
        keys, weights = q.indices[a:b], q.data[a:b]
        visits[row] = columns[keys].sum()
        for shift in (0, 1, 3, 2):
            arm = (row + shift) % 4
            tail = len(keys), keys, weights, *layouts[arm], scores[arm], order[arm]
            if not arm:
                duration = flat(n, weights, layouts[0][2], *tail)
            else:
                fn = short if arm == 3 else full
                duration = fn(n, n if arm == 1 else WIDTH, *tail)
            ns[arm, row] = duration
        check(np.isfinite(scores[0]).all(), 'Nonfinite accumulation')
        for j in range(1, 4):
            check(np.array_equal(scores[0].view('u4'), scores[j].view('u4')), 'Score drift')
            check(np.array_equal(order[0, :100], order[j, :100]), 'Selection drift')
        if step < 0:
            continue
        if row < 32:
            truth = np.zeros(n)
            for key, w in zip(keys, weights, strict=True):
                lo, hi = base.indptr[key:key + 2]
                idx = base.indices[lo:hi]
                truth[idx] += float(w) * base.data[lo:hi].astype(float)
            maximum = max(maximum, float(abs(truth - scores[0]).max()))
            np.testing.assert_allclose(scores[0], truth, rtol=2.e-5, atol=1.e-5)
            np.testing.assert_array_equal(order[0, :100], np.argsort(-scores[0], kind='stable')[:100])
        trace.update(order[0, :100].tobytes())
        if verbose and row + 1 in (32, 256, 768, len(visits)):
            print('Verified', row + 1, flush=True)
    return ns, visits, dict(max_abs_error=maximum, order_hash=trace.hexdigest(), rows=len(visits),
                            checked_scores=n * len(visits), total_visits=int(visits.sum()))


def audit(tmp, name, code):
    start = time.monotonic()
    check(15 in os.sched_getaffinity(0), 'CPU')
    os.sched_setaffinity(0, {15})
    info = Path('/proc/cpuinfo').read_text().split('\n\n', 1)[0].splitlines()
    fields = {k.strip(): v.strip() for k, v in (s.split(':', 1) for s in info if ':' in s)}
    check(platform.machine() == 'x86_64' and {'avx2', 'fma', 'f16c'} <= set(fields['flags'].split()), 'CPU')
    compiler = subprocess.check_output(['g++', '-dumpfullversion'], text=True).strip()
    engine = native(tmp)
    q, base = inputs()
    print('Inputs', q.shape, base.shape, base.nnz, flush=True)
    layouts, sizes = prepare(tmp, q, base)
    print('Verified physical layout', flush=True)
    ns, visits, checks = trial(q, base, layouts, engine, verbose=True)
    tiles = (base.shape[0] + WIDTH - 1) // WIDTH
    data = summaries(ns, sizes, visits, np.diff(q.indptr), tiles)
    times = ROOT / 'logs' / (name + '-times.npz')
    with times.open('xb') as f:
        np.savez(f, elapsed_ns=ns, visits=visits)
    return dict(run=name, stage='L2.67-fit-cpu', source=SOURCE, parent=HYBRID, times=digest(times),
                code=code, compiler=compiler, pin=15, flags=FLAGS, cpu=fields['model name'], seed=SEED,
                seconds=time.monotonic() - start, tiles=tiles, width=WIDTH, postings=base.nnz,
                keys=base.shape[1], checks=checks, **data)


def main():
    name, = sys.argv[1:]
    check(name == CODE.name and name.isalnum() and os.environ['CUDA_VISIBLE_DEVICES'] == '-1', 'CPU binding')
    check(Path(tempfile.gettempdir()).resolve() == (ROOT / 'tmp').resolve(), 'Temporary storage')
    code = {p.name: digest(p) for p in CODE.iterdir() if p.is_file()}
    # The only durable output is a unique CPU log. No GPU state or result folder.
    with (ROOT / 'results/j6403/receipt.json').open('rb') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            with socket.create_connection(('100.116.110.26', 8008), 1.5):
                raise RuntimeError('ClearML reachable: configure tracking first')
        except OSError:
            print('ClearML unavailable; local record', flush=True)
        log = ROOT / 'logs' / name
        check(not log.with_suffix('.json').exists(), 'Prior audit')
        save(log.with_suffix('.lock'), dict(code=code, source=SOURCE, parent=HYBRID))
        with tempfile.TemporaryDirectory(prefix='l2-67-') as folder:
            record = audit(Path(folder), name, code)
        record['lock'] = digest(log.with_suffix('.lock'))
        sha = save(log.with_suffix('.json'), record)
        print('Verified receipt', sha, flush=True)


if __name__ == '__main__':
    main()
