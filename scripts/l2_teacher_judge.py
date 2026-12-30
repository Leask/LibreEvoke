"""Evaluate only the pinned informative Bengali FIT exposures."""

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l2_fiqa_run import ROOT, parent, run
from l2_teacher_panel import SEED, SOURCE, chunk, offline, panel, prior
from l2_teacher_cross import STAGE, DENSE, DENSE_STAGE
from l2_teacher_dense import aligned
from l2_teacher_gain import judge

CROSS = 't7012'


def artifact(name, upstream, stage):
    root = ROOT / 'results' / name
    h = digest(root / 'receipt.json')
    folder, meta = parent(name, h)
    check(meta['parent'] == upstream and meta['stage'] == stage, 'Student lineage')
    return folder, h, meta


def subset(root, role, ids):
    result = np.zeros(len(ids), dtype=bool)
    order, rows = [], []
    for f in sorted(root.glob(role + '-*.npz')):
        start = int(f.stem.split('-')[1])
        if start > ids.max():
            break
        x = sparse.load_npz(f)
        ix = np.flatnonzero((ids >= start) & (ids < start + x.shape[0]))
        check(not result[ix].any(), 'Overlap')
        if len(ix):
            rows.append(x[ids[ix] - start])
            order.append(ix)
            result[ix] = True
    check(result.all(), 'Missing selected rows')
    return sparse.vstack(rows, format='csr')[np.argsort(np.concatenate(order))]


def score_student(rows):
    base, sig, _ = artifact('j6612', SOURCE, 'L2.66b-bengali-encoding')
    lex, pin, meta = artifact('j6613', sig, 'L2.66c-siblings')
    alpha = meta['summary']['alpha']
    check(meta['summary']['training_questions'] == 979 and 0. < alpha and rows['qid'].max() < 979, 'Fit')
    q = subset(base, 'query', rows['qid'])
    d = subset(base, 'document', rows['docid'])
    lq = sparse.load_npz(lex / 'lq.npz').tocsr()[rows['qid']]
    ld = sparse.load_npz(lex / 'ld.npz').tocsr()[rows['docid']]
    own, take = rows['owner'], rows['take']

    def dot(x, y):
        left = x[own].astype(float)
        right = y[take].astype(float)
        v = np.asarray(left.multiply(right).sum(axis=1)).ravel()
        verify = [(left[i:i + 1] @ right[i:i + 1].T)[0, 0] for i in range(32)]
        np.testing.assert_allclose(v[:32], verify, atol=1.e-12, rtol=0.)
        return v

    return dot(q, d) + alpha * dot(lq, ld), dict(encoder=sig, lexical=pin, alpha=alpha)


def verified(dense, cross, rows):
    def read(folder):
        with np.load(folder / 'scores.npz', allow_pickle=False) as z:
            for k, a in rows.items():
                np.testing.assert_array_equal(a, z[k])
            values = z['values']
        check(values.shape == (3991, 2), 'Panel edges')
        return values

    def stack(role):
        vectors, n = [], 0
        for path in sorted(dense.glob(role + '-*.npz')):
            with np.load(path, allow_pickle=False) as z:
                check(z['start'] == n and z['stop'] == n + len(z['vectors']), 'Shard order')
                vectors.append(z['vectors'])
                n += len(vectors[-1])
        return np.vstack(vectors)

    d, c = read(dense), read(cross)
    ref = aligned(stack('query'), stack('document'), rows)
    np.testing.assert_array_equal(ref, d)
    cursor = 0
    for path in sorted(cross.glob('logits-*.npz')):
        with np.load(path, allow_pickle=False) as z:
            v = z['values']
            np.testing.assert_array_equal(z['edges'], np.arange(cursor, cursor + len(v)))
            np.testing.assert_array_equal(v, c[cursor:cursor + len(v)])
            cursor += len(v)
    check(cursor == len(c), 'Logit coverage')
    return d, c


def experiment(out):
    _, _, rows, info = panel()
    dense, h, _ = prior(DENSE, DENSE_STAGE, SOURCE, info)
    cross, sig, _ = prior(CROSS, STAGE, h, info)
    d, c = verified(dense, cross, rows)
    hybrid, source = score_student(rows)
    raw = np.column_stack([hybrid, d[:, 0], c[:, 0], d[:, 1], c[:, 1]])
    report, values, gross = judge(raw, rows)
    counts = report['counts']
    check((counts['pairs'], counts['outside'], counts['outside_questions']) == (5113, 3434, 508),
          'Unexpected coverage')
    files = {}
    chunk(out, files, 'panel.npz', raw=raw, values=values, gross=gross, **rows)
    return dict(parent=sig, dense=h, files=files, panel=info, bootstrap_seed=SEED, **source, **report)


if __name__ == '__main__':
    offline()
    run('L2.70c-opposition', experiment)
