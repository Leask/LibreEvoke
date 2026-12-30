"""Full collection transfer to the fixed Bengali FIT population."""

import resource

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l2_answer_metrics import metrics, reference
from l2_fiqa_run import CODE, ROOT, parent, run
from l2_guard import MODES, SEED, bins, qualify
from l2_teacher_panel import SOURCE, chunk, offline, panel

FIT = 'u7101'
FINGERPRINT = '572eb6a167eb5e0584dbaac5f754ef528dae71af881996801db6468e7a228f48'
FIELDS = ('ndcg', 'recall', 'coverage', 'strict')


def prior(name, stage):
    h = digest(ROOT / 'results' / name / 'receipt.json')
    root, data = parent(name, h)
    check(data['stage'] == stage, 'Stage')
    return root, data, h


def frozen():
    folder, rec, sig = prior(FIT, 'L2.71a-frontier-fit')
    check(rec['training_seed'] == SEED, 'Seed')
    for name, h in rec['code'].items():
        check(digest(CODE / name) == h, 'File: ' + name)
    with np.load(folder / 'weights.npz', allow_pickle=False) as z:
        steps = {k: z[k] for k in MODES}
    for k, v in steps.items():
        np.testing.assert_array_equal(v, rec['coefficients'][k])
        check(np.linalg.norm(v) <= .25 + 1.e-12, 'Radius')
    return steps, sig


def target():
    _, _, rows, info = panel()
    check(info['fingerprint'] == FINGERPRINT, 'Panel identity')
    base, enc, h = prior('j6612', 'L2.66b-bengali-encoding')
    lex, rec, key = prior('j6613', 'L2.66c-siblings')
    check(enc['parent'] == SOURCE and rec['parent'] == h, 'Provenance')
    alpha = rec['summary']['alpha']
    check(0. < alpha and rows['qid'].max() < 979, 'Calibration')

    def read(role, n):
        size = 0
        blocks = []
        for name in sorted(enc['files']):
            if not name.startswith(role + '-') or not name.endswith('.npz'):
                continue
            check(int(name.split('-')[1].split('.')[0]) == size, 'Shard order')
            block = sparse.load_npz(base / name)
            blocks.append(block[:n - size].astype('f4'))
            size += blocks[-1].shape[0]
            if size == n:
                break
        check(size == n, 'Coverage')
        return sparse.vstack(blocks, format='csr')

    query = read('query', 979)[rows['qid']]
    documents = read('document', 297265)
    lq = sparse.load_npz(lex / 'lq.npz').tocsr()[rows['qid']].astype(float) * alpha
    ld = sparse.load_npz(lex / 'ld.npz').astype('f4')
    q = sparse.hstack([query, lq], format='csr', dtype='f4')
    index = sparse.hstack([documents, ld], format='csc', dtype='f4')
    q.sort_indices()
    index.sort_indices()
    check(q.has_canonical_format and index.has_canonical_format and q.shape[1] == index.shape[1], 'Layout')
    check((q.data > 0.).all() and (index.data > 0.).all(), 'Support')
    labels = []
    count = 0
    for i in range(len(rows['qid'])):
        mask = rows['owner'] == i
        y = rows['grade'][mask]
        count += int(y.sum() * (len(y) - y.sum()))
        labels.append((rows['docid'][rows['take'][mask]], 1 + 2 * y, np.zeros(len(y), bool)))
    check(len(labels) == 531 and count == 5113, 'Population')
    return q, index, labels, rows['groups'], key


def compare(scores, groups):
    _, group = np.unique(groups, return_inverse=True)
    sizes = np.bincount(group)
    check(len(sizes) == 529, 'Groups')
    draws = np.random.default_rng(SEED).integers(len(sizes), size=(4096, len(sizes)))
    denominator = sizes[draws].sum(axis=1)
    result = {}
    for name in scores:
        if name == 'Guard':
            continue
        result[name] = {}
        for k, v in zip(FIELDS, (scores['Guard'] - scores[name]).T, strict=True):
            sample = np.bincount(group, weights=v)[draws].sum(axis=1) / denominator
            result[name][k] = dict(mean=float(v.mean()), ci=np.quantile(sample, [.025, .975]).tolist(),
                                   better=int((v > 1.e-9).sum()), worse=int((v < -1.e-9).sum()))
    return result


def evaluate(out):
    steps, sig = frozen()
    q, index, labels, groups, key = target()
    df = np.diff(index.indptr)
    bucket = np.empty(q.nnz, dtype=int)
    for a, b in zip(q.indptr[:-1], q.indptr[1:]):
        bucket[a:b] = bins(q.indices[a:b], q.data[a:b], df, index.shape[0])
    scores, means, costs, work = {}, {}, {}, {}
    inverted = index.T
    for name in ('Hybrid', 'Semantic', 'Lexical', *MODES):
        v = q.astype(float)
        if name in steps:
            v.data *= 1. + steps[name][bucket]
        elif name != 'Hybrid':
            keep = (v.indices < 32768) == (name == 'Semantic')
            v.data[~keep] = 0.
            v.eliminate_zeros()
        visits = v.astype(bool).astype('i8') @ df.astype('i8')
        if name in steps:
            np.testing.assert_array_equal(v.indptr, q.indptr)
            np.testing.assert_array_equal(v.indices, q.indices)
            np.testing.assert_array_equal(visits, work['Hybrid'])
        work[name] = visits
        start, stop = (0, 32768) if name == 'Semantic' else (32768 if name == 'Lexical' else 0, len(df))
        costs[name] = dict(mean=float(visits.mean()), p95=float(np.percentile(visits, 95)),
                           postings=int(df[start:stop].sum()))
        table = []
        for a in range(0, len(labels), 16):
            slab = (v[a:a + 16] @ inverted).toarray()
            for i, row in enumerate(slab, a):
                y = metrics(row, *labels[i])
                if i < 32:
                    np.testing.assert_allclose(y, reference(row, *labels[i]), atol=1.e-12, rtol=1.e-12)
                table.append(y[[0, 1, 2, 5]])
        data = np.stack(table)
        check(np.isfinite(data).all() and data.min() >= 0., 'Eligibility')
        scores[name] = data
        means[name] = dict(zip(FIELDS, data.mean(axis=0).tolist(), strict=True))
        print('Completed', name, len(data), flush=True)
    differences = compare(scores, groups)
    files = {}
    chunk(out, files, 'scores.npz', groups=groups, **scores, **{'df_' + k: v for k, v in work.items()})
    return dict(parent=sig, target=key, fingerprint=FINGERPRINT, files=files, bootstrap_seed=SEED,
                means=means, costs=costs, differences=differences, summary=qualify(differences),
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    offline()
    run('L2.71b-frontier-transfer', evaluate)
