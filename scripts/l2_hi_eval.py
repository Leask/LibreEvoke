"""Single-use full-corpus readout of the frozen L2.76 transfer pilot."""

import resource
import time

import numpy as np
from scipy import sparse

from l1_encode import check
from l2_answer_metrics import metrics, reference
from l2_bn_fit import bm25
from l2_evidence_supply import norm
from l2_fiqa_run import parent, run
from l2_hi_encode import ENCODE
from l2_hi_freeze import ALPHA
from l2_hi_supply import FIT, SUPPLY, frozen, keys, load, verified
from l2_projection import ARMS
from l2_projection_fit import SEED, TAP, normalized
from l2_shape import partition
from l2_teacher_panel import chunk, offline

REFS = ('Hybrid', 'Semantic', 'Human', 'Wrong', 'Mean', 'Scramble')
FIELDS = ('ndcg', 'recall', 'coverage', 'strict')
BOOT = 27301


def project(w, h, e, matrix, ptr):
    """Flat CSR projections, including rows with fewer than 64 keys."""
    check(np.all(np.diff(ptr) > 0) and ptr[0] == 0 and ptr[-1] == len(w), 'Alignment')
    check(np.linalg.norm(matrix, ord=2) <= .25 + 1.e-10, 'Spectral')
    u = ((e @ matrix) * h).sum(1)
    totals = np.add.reduceat(w, ptr[:-1])
    mu = np.add.reduceat(u * w, ptr[:-1]) / totals
    v = w * (1. + u - np.repeat(mu, np.diff(ptr)))
    check(w.min() > 0. and np.max(abs(v / w - 1.)) <= .5 + 1.e-10, 'Weight')
    np.testing.assert_allclose(np.add.reduceat(v, ptr[:-1]), totals, atol=1.e-12, rtol=1.e-12)
    return v, np.add.reduceat(abs(v - w), ptr[:-1]) / (2. * totals)


def readers(path, q):
    trace, _ = parent('p7501', TAP)
    with np.load(trace / 'tokens.npz', allow_pickle=False) as z:
        vocab = normalized(z['dictionary'])
    with np.load(path / 'witness.npz', allow_pickle=False) as z:
        h, mean = normalized(z['h']), z['mean'].astype(float)
    mean /= np.maximum(1., np.linalg.norm(mean, axis=1, keepdims=True))
    perm = np.random.default_rng(SEED).permutation(len(vocab))
    rows = {}
    effects = {}
    with np.load(frozen() / 'freeze.npz', allow_pickle=False) as z:
        for name in ARMS:
            e = vocab[perm[q.indices] if name == 'Scramble' else q.indices]
            token = np.repeat(mean, np.diff(q.indptr), axis=0) if name == 'Mean' else h
            x = q.copy()
            start = time.monotonic()
            x.data, moved = project(q.data, token, e, z[name], q.indptr)
            effects[name] = dict(seconds=time.monotonic() - start, moved=float(moved.mean()))
            rows[name] = x
    return rows, effects


def stamp(group, results):
    """Resample whole components, retaining the original per-query weighting."""
    sizes = np.bincount(group)
    check(len(sizes) >= 30 and sizes.min() > 0, 'Insufficient groups')
    draws = np.random.default_rng(BOOT).integers(len(sizes), size=(4096, len(sizes)))
    paired = {}
    for name in (*REFS, 'Lexical'):
        diff = results['Token'] - results[name]
        record = paired[name] = {}
        for j, field in enumerate(FIELDS):
            delta = diff[:, j]
            ok = results[name][:, j] >= 0.
            np.testing.assert_array_equal(ok, results['Token'][:, j] >= 0.)
            if not ok.any():
                check(field == 'strict', 'Missing scores')
                record[field] = None
                continue
            sums = np.bincount(group, weights=delta * ok)[draws].sum(1)
            count = np.bincount(group, weights=ok.astype(float))[draws].sum(1)
            sample = sums[count > 0] / count[count > 0]
            v = delta[ok]
            record[field] = dict(mean=float(v.mean()), ci=np.quantile(sample, [.025, .975]).tolist(),
                                 draws=len(sample), better=int((v > 1.e-9).sum()), worse=int((v < -1.e-9).sum()))
    return paired


def qualifies(table):
    rank = all(table[k]['ndcg']['mean'] >= (.005 if k in REFS[:2] else .002)
               and table[k]['ndcg']['ci'][0] > 0. for k in REFS)
    recall = all(table[k]['recall']['ci'][0] >= -.002 for k in REFS)
    return dict(rank=rank, recall=recall, advance=rank and recall)


def targets(topics, docs, labels):
    offset = {doc: j for j, doc in enumerate(docs)}
    data = []
    for q in topics:
        row = labels.get(q, {})
        idx = np.array([offset[k] for k in row], dtype=int)
        y = 1 + 2 * np.array(list(row.values()), dtype=int)
        data.append((idx, y, np.zeros(len(y), dtype=bool)))
    return data


def score(q, index, truth):
    table = []
    for a in range(0, len(truth), 16):
        slab = (q[a:a + 16] @ index.T).toarray()
        for i, row in enumerate(slab, a):
            if not len(truth[i][0]):
                check(np.isfinite(row).all() and row.min() >= 0., 'Invalid scores')
                table.append([0., 0., 0., -1.])
                continue
            values = metrics(row, *truth[i])
            if i < 32:
                np.testing.assert_allclose(values, reference(row, *truth[i]), atol=1.e-12, rtol=0.)
            table.append(values[[0, 1, 2, 5]])
    return np.stack(table)


def documents(root, meta, n):
    parts = []
    size = 0
    for f in sorted(meta['files']):
        if f.startswith('document-') and f.endswith('.npz'):
            check(f == f'document-{size:06d}.npz', 'Offset')
            x = sparse.load_npz(root / f)
            check(x.shape[1] == 32768 and x.has_canonical_format and x.data.min() > 0., 'Keys')
            parts.append(x)
            size += x.shape[0]
    check(size == n and size == meta['document']['rows'], 'Corpus')
    return sparse.vstack(parts, format='csr')


def experiment(out):
    src, info, pin = verified('h7602', SUPPLY)
    root, meta, model = verified('h7603', ENCODE)
    check(meta['parent'] == pin and info['parent'] == FIT and info['summary']['ready'], 'Chain')
    topics, docs, labels = load(src)
    truth = targets(topics, docs, labels)
    _, groups = partition(keys(topics, docs, labels))
    _, unique = np.unique([norm(x) for x in topics.values()], return_inverse=True)
    check(len(set(groups)) == info['summary']['groups'], 'Clusters')
    q = sparse.load_npz(root / 'q.npz').astype(float)
    check(q.shape == (len(topics), 32768) and q.has_canonical_format, 'Coverage')
    trained, effects = readers(root, q)
    lq, ld = bm25(list(topics.values()), ['\n'.join(x).strip() for x in docs.values()])
    alpha = lq.astype(float)
    alpha.data = (alpha.data * ALPHA).astype('f4').astype(float)
    d = documents(root, meta, len(docs))
    index = sparse.hstack((d, ld), format='csc', dtype=float)
    check(index.has_canonical_format, 'Index')
    del d, ld, docs
    df = np.diff(index.indptr).astype('i8')
    cases = dict(Hybrid=(q, alpha), Semantic=(q, alpha * 0.), Lexical=(q * 0., lq))
    cases.update({name: (x, alpha) for name, x in trained.items()})
    work, scores, means, costs = {}, {}, {}, {}
    for name, parts in cases.items():
        start = time.monotonic()
        x = sparse.hstack(parts, format='csr', dtype=float)
        x.eliminate_zeros()
        check(x.has_canonical_format and (x.data > 0.).all(), 'Query')
        visits = x.astype(bool).astype('i8') @ df
        if name in ARMS:
            np.testing.assert_array_equal(visits, work['work_Hybrid'])
        work['work_' + name] = visits
        data = scores[name] = score(x, index, truth)
        means[name] = {k: float(v[v >= 0.].mean()) if (v >= 0.).any() else None
                       for k, v in zip(FIELDS, data.T, strict=True)}
        costs[name] = dict(keys=x.nnz, mean=float(visits.mean()), p95=float(np.percentile(visits, 95)),
                           seconds=time.monotonic() - start)
        print('Checked', name, len(data), flush=True)
    differences = dict(query=stamp(unique, scores), component=stamp(groups, scores))
    gates = {k: qualifies(v) for k, v in differences.items()}
    files = {}
    chunk(out, files, 'scores.npz', **scores, **work, component=groups, query=unique)
    return dict(parent=model, freeze=FIT, supply=pin, files=files, bootstrap_seed=BOOT,
                effects=effects, costs=costs, means=means, differences=differences, gates=gates,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                summary=dict(advance=all(x['advance'] for x in gates.values()), postings=index.nnz,
                             queries=len(truth), unique=len(set(unique)), components=len(set(groups))))


if __name__ == '__main__':
    offline()
    run('L2.76d-Hindi-transfer', experiment)
