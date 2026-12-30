"""Rio-only offline audit of TRAIN posting support. Never load query text or qrels."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from l3_df_sample import Benchmark, Groups, Support, p95, qualifies, reference, require


DATA = '12164e1393e8388ff67f03f1355b62f7c201d9b18d3cd37469e48f847bc429d2'
CODES = 'fca32af4f00dc1c0326ba07e8cb54b64c0ecf9aacc469ea7c1ea4037b03c9b31'
N = 403666


def file(root, name, expected=None):
    path = root / name
    require(path.parent == root and path.resolve() == path and path.is_file(), 'Path')
    if expected is not None:
        with path.open('rb') as stream:
            require(hashlib.file_digest(stream, 'sha256').hexdigest() == expected, 'Digest')
    return path


def parent(root, job, pin):
    folder = root / job
    require(not (folder / 'failure.json').exists() and not (folder / 'failure.json').is_symlink(),
            'Parent failure')
    require(json.loads(file(folder, 'done.json').read_bytes()) == {'receipt': pin}, 'Parent done')
    info = json.loads(file(folder, 'receipt.json', pin).read_bytes())
    file(folder, 'lock.json', info['lock'])
    require(info['run'] == job, 'Parent run')
    return folder, info


def manifest(root, info):
    def source(name):
        return file(root, name, info['files'][name])

    roles = json.loads(source('roles.json').read_bytes())
    fit = roles['sets']['fit']
    keep = roles['keep']
    require(len(set(fit)) == len(fit) == 1455 and set(keep) <= set(fit), 'FIT')
    wanted = [k for q in fit for k in keep.get(q, ())]
    require(len(wanted) == len(set(wanted)) == 16263, 'Retained')
    require(all(k.split('_')[0] == q for q in fit for k in keep.get(q, ())), 'Own thread')
    positions, group, threads = {}, {}, []
    with source('antique-collection.txt').open('rb') as stream:
        for i, line in enumerate(stream):
            cut = line.index(b'\t')
            key = line[:cut].decode('ascii')
            require(key not in positions, 'Duplicate document')
            positions[key] = i
            thread = key.split('_')[0]
            threads.append(group.setdefault(thread, len(group)))
    require(len(positions) == N, 'Corpus')
    selected = np.array([positions[k] for k in wanted])
    outside = np.array([positions[k] for q in fit[256:] for k in keep.get(q, ())])
    threads = np.array(threads)
    require(not set(threads[outside]) & {group[q] for q in fit[:256] if q in group}, 'Overlap')
    return selected, outside, threads


def blocks(root, files, role):
    # The next query block mixes FIT and readout, never even hash it here.
    require(role in ('document', 'query'), 'Role')
    ticks = [0, 32, 256]
    if role == 'document':
        ticks.extend(range(4096, N, 4096))
        ticks.append(N)
    parts = []
    for a, b in zip(ticks[:-1], ticks[1:], strict=True):
        name = f'{role}-{a:06d}.npz'
        with np.load(file(root, name, files[name]), allow_pickle=False) as z:
            require(int(z['start']) == a and tuple(z['shape']) == (b - a, 32768), 'Bounds')
            values, keys, indptr = z['data'], z['indices'], z['indptr']
            require(values.dtype == np.float16 and np.isfinite(values).all()
                    and (values > 0).all(), 'FP16')
            x = sparse.csr_matrix((np.ones(len(values), dtype='u1'), keys, indptr),
                                  shape=(b - a, 32768))
            require(x.has_canonical_format and x.nnz == len(values), 'Sorted support')
            parts.append(x)
    return Support(sparse.vstack(parts, format='csr'), 192 if role == 'document' else 64)


def prefix(q, docs, sample):
    rows, visits = [], []
    for i in range(32):
        keys = q.indices[q.offset[i]:q.offset[i + 1]]
        rows.append(reference(keys, docs.df, sample))
        visits.append(sum(int(sample[k]) for k in keys))
    return rows, visits


def audit(base):
    root = Path(base) / 'results'
    a, src = parent(root, 'j6401', DATA)
    b, enc = parent(root, 'j6402', CODES)
    require(src['stage'] == 'L2.64a-judgments' and enc['parent'] == DATA
            and enc['stage'] == 'L2.64b-answer-encoding', 'Lineage')
    selected, outside, threads = manifest(a, src)
    docs = blocks(b, enc['files'], 'document')
    q = blocks(b, enc['files'], 'query')
    require(q.rows == 256 and docs.rows == N and docs.matrix.nnz == 72568343, 'Shape')
    np.testing.assert_array_equal(docs.df, np.asarray(docs.matrix.sum(axis=0)).ravel())
    truth = prefix(q, docs, docs.df)
    reverse = prefix(q, docs, N - docs.df)
    bench = Benchmark(q, docs)
    exact = bench.report(docs.df, N, truth)
    require(exact['pooled'] == 0. and bench.report(N - docs.df, N, reverse)['pooled'] == 1.,
            'Both extremes')

    def evaluate(ids):
        counts = docs.sampled(ids)
        return bench.report(counts, len(ids), prefix(q, docs, counts))

    judged, other = evaluate(selected), evaluate(outside)
    lengths = Groups(docs.lengths, selected)
    cluster = Groups(threads, selected)
    draws = []
    for s in range(32):
        order = np.random.default_rng(30130 + s).permutation(N)
        sample = lengths.matched(np.random.default_rng(30230 + s))
        block = cluster.threads(np.random.default_rng(30330 + s))
        arms = dict(U1024=order[:1024], U4096=order[:4096], Uout=order[:len(outside)],
                    U=order[:len(selected)], M=sample, T=block)
        draws.append({key: evaluate(ids) for key, ids in arms.items()})
    require(parent(root, 'j6401', DATA)[1] == src and parent(root, 'j6402', CODES)[1] == enc,
            'Parent changed')
    return dict(data=DATA, codes=CODES, queries=q.rows, documents=docs.rows,
                postings=docs.matrix.nnz, q_min=int(q.lengths.min()), q_max=int(q.lengths.max()),
                visited_keys=int(np.count_nonzero(q.df)), threads=int(len(cluster.target)),
                key_visits=int(bench.cost.sum()), avg=float(bench.cost.mean()), p95=int(p95(bench.cost)),
                average_length=float(docs.lengths.mean()),
                judged_length=float(docs.lengths[selected].mean()), J=judged, Jout=other, draws=draws,
                J_flag=judged['pooled'] > max(d['U']['pooled'] for d in draws),
                Jout_flag=other['pooled'] > max(d['Uout']['pooled'] for d in draws),
                passing={arm: sum(qualifies(d[arm]) for d in draws) for arm in ('U4096', 'U')},
                relevance_scored=False, trained=False)
