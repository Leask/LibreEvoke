"""Train once on fixed Bengali FIT. No target data or target loader."""

import json
import resource

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l2_depth_extract import BENGALI, LEXICAL, PANEL, STAGE, WEMM, source
from l2_depth_kd import ARMS, P, contrast, decision, design, fit, moves, objective
from l2_fiqa_run import CODE, ROOT, parent, run
from l2_teacher_panel import chunk, offline

DEPTH = 'd7301'


def frozen(data, q):
    path = ROOT / 'results' / DEPTH
    sig = json.loads((path / 'done.json').read_text())['receipt']
    folder, meta = parent(DEPTH, sig)
    check(meta['stage'] == STAGE and meta['parent'] == PANEL and meta['encoder'] == BENGALI, 'Capture')
    for k, h in meta['code'].items():
        check(digest(CODE / k) == h, 'File: ' + k)
    with np.load(folder / 'depth.npz', allow_pickle=False) as z:
        for k, ref in dict(keys=q.indices, weights=q.data, ptr=q.indptr, ids=data['qid']).items():
            np.testing.assert_array_equal(z[k], ref)
        x = z['features']
    check(x.shape == (q.nnz, P) and np.isfinite(x).all(), 'Witness')
    return x, sig


def bank(data, q):
    enc = ROOT / 'results/j6612'
    lex, info = parent('j6613', LEXICAL)
    check(info['parent'] == BENGALI, 'Lexical origin')
    weights = info['summary']['alpha']
    lq = sparse.load_npz(lex / 'lq.npz').tocsr()[data['qid']]
    ld = sparse.load_npz(lex / 'ld.npz').tocsr()[data['docid']]
    b = (lq.astype(float) @ ld.T).toarray() * weights
    chunks, order, cursor = [], [], 0
    for path in sorted(enc.glob('document-*.npz')):
        check(cursor == int(path.stem.split('-')[1]), 'Passages')
        x = sparse.load_npz(path)
        ix = np.flatnonzero((data['docid'] >= cursor) & (data['docid'] < cursor + x.shape[0]))
        chunks.append(x[data['docid'][ix] - cursor])
        cursor += x.shape[0]
        order.extend(ix)
    np.testing.assert_array_equal(np.sort(order), np.arange(3530))
    d = sparse.vstack(chunks, format='csr')[np.argsort(order)].astype(float)
    h = (q.astype(float) @ d.T).toarray() + b
    root, _ = parent('t7011', WEMM)

    def stack(name):
        blocks = []
        for f in sorted(root.glob(name + '-*.npz')):
            with np.load(f, allow_pickle=False) as z:
                check(z['start'] == sum(map(len, blocks)), 'Vectors')
                blocks.append(z['vectors'])
        return np.vstack(blocks).astype(float)

    similarities = stack('query') @ stack('document').T
    check(similarities.shape == h.shape == (531, 3530), 'Bank')
    teacher = np.stack([similarities, similarities[data['swap']]], axis=2)
    panel_root, _ = parent('t7013', PANEL)
    ix = data['owner'], data['take']
    with np.load(panel_root / 'panel.npz', allow_pickle=False) as z:
        for k, ref in data.items():
            np.testing.assert_array_equal(z[k], ref)
        np.testing.assert_allclose(h[ix], z['raw'][:, 0], atol=1.e-12, rtol=0.)
        np.testing.assert_allclose(teacher[ix], z['raw'][:, [1, 3]], atol=1.e-12, rtol=0.)
    return h, d, b, teacher


def compile_scores(q, x, d, b, ids, beta, mode):
    query = q.astype(float)
    query.data *= moves(x, beta, mode)
    np.testing.assert_allclose(query.sum(), q.data.astype(float).sum(), rtol=1.e-12)
    return (query @ d[ids].T).toarray()[0] + b[ids]


def train(out):
    _, q, data = source()
    features, sig = frozen(data, q)
    h, d, b, teacher = bank(data, q)
    items, selections, designs = [], [], []
    for i, s in enumerate(h):
        mask = data['owner'] == i
        known = data['take'][mask]
        opponents = contrast(s, known)
        ids = np.r_[opponents, known]
        row = q[i:i + 1].astype(float)
        x = features[q.indptr[i]:q.indptr[i + 1]]
        a = d[ids][:, row.indices] @ (row.data[:, None] * x)
        items.append(design(s[ids], a, data['grade'][mask], teacher[i, opponents]))
        selections.append(opponents)
        designs.append((ids, a))
    check(sum(len(pairs) for pairs, _ in items) == 5113, 'Preferences')
    _, audit, _ = objective(items, 'Depth')
    stats = dict(Hybrid=audit(np.zeros(P)))
    weights = {}
    for mode in ARMS:
        beta, report = fit(items, mode)
        for i, (ids, a) in enumerate(designs):
            x = features[q.indptr[i]:q.indptr[i + 1]]
            score = compile_scores(q[i:i + 1], x, d, b[i], ids, beta, mode)
            np.testing.assert_allclose(score, h[i, ids] + a @ beta, atol=1.e-12, rtol=0.)
        stats[mode] = report
        weights[mode] = beta
        print('Verified', mode, report, flush=True)
    files = {}
    chunk(out, files, 'fit.npz', bank=np.stack(selections), **weights)
    return dict(parent=sig, panel=PANEL, teacher=WEMM, files=files, arms=stats,
                summary=decision(stats), peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    offline()
    run('L2.73b-distil', train)
