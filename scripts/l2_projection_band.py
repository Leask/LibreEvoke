"""Fit two source-only Band arms, preserving the original human objective."""

import json
import resource

import numpy as np
from scipy import sparse
import torch

from l1_encode import check, digest
from l2_depth_extract import BENGALI, LEXICAL, WEMM
from l2_depth_student import bank
from l2_fiqa_run import CODE, ROOT, parent, run
from l2_projection import solve
from l2_projection_eval import restore
from l2_projection_fit import load, targets
from l2_projection_reduce import fingerprint
from l2_projection_teacher import EXPAND, SLATES, original, vectors
from l2_projection_trace import SEED
from l2_teacher_panel import chunk, device, offline

FIT = 'L2.85b-Band-fit'
ANCHOR = '8a9a7bc1b47e838be8799c6eb83806b82cb222e6dae0aecb5beab8b4f35d7da2'
ARMS = dict(Band='Token', WrongBand='Wrong')


def verified(name, stage):
    signature = json.loads((ROOT / 'results' / name / 'done.json').read_text())['receipt']
    folder, src = parent(name, signature)
    check(src['stage'] == stage and src['run'] == name and src['summary']['ready'], 'Stage')
    for k, h in src['code'].items():
        check(digest(CODE / k) == h, 'Drift: ' + k)
    return folder, src, signature


def pick(roster, fold, k):
    ids, slots = np.where(roster['sides'] == k)
    np.testing.assert_array_equal(ids, np.flatnonzero(fold != k))
    return roster['selected'][ids, slots]


def standard(x):
    sigma = x.std(axis=1, keepdims=True)
    check(np.isfinite(x).all() and sigma.min() > 1.e-12, 'Teacher variance')
    return (x - x.mean(1, keepdims=True)) / sigma


def lookup(ids, times, n):
    inverse = np.full(n, -1, dtype='i8')
    check(len(np.unique(ids)) == len(ids) and ids.min() >= 0 and ids.max() < n, 'Duplicate ID')
    inverse[ids] = np.arange(len(ids))
    check(times.min() >= 0 and times.max() < n and (inverse[times] >= 0).all(), 'Missing passage')
    return inverse[times]


def candidates(rows, folder, n, q):
    with np.load(folder / 'nomination.npz', allow_pickle=False) as store:
        z = dict(store)
    check(fingerprint([z['sides'], z['selected']]) == SLATES['Band'], 'Selection')
    for k in ('docid', 'qid'):
        np.testing.assert_array_equal(rows[k], z[k])
    saved, _ = original()
    tv = vectors(saved, 'query', len(q.indptr) - 1).astype(float)
    cached = vectors(saved, 'document', len(z['docid']))
    more = vectors(folder, 'document', n)
    dense = np.vstack([cached, more])
    ids = np.r_[z['docid'], z['new']]
    teacher = np.r_[np.arange(len(cached)), z['lookup']]
    check(teacher.min() >= 0 and teacher.max() < len(dense), 'Vector mapping')
    enc, _ = parent('j6612', BENGALI)
    blocks, order, start = [], [], 0
    for f in sorted(enc.glob('document-*.npz')):
        check(int(f.stem.split('-')[1]) == start, 'Source order')
        x = sparse.load_npz(f)
        take = np.flatnonzero((ids >= start) & (ids < start + x.shape[0]))
        blocks.append(x[ids[take] - start])
        order.extend(take)
        start += x.shape[0]
    check(start == 297265 and len(order) == len(ids), 'Source')
    docs = sparse.vstack(blocks, format='csr')[np.argsort(order)].astype(float)
    lex, info = parent('j6613', LEXICAL)
    lq = sparse.load_npz(lex / 'lq.npz').tocsr()[rows['qid']].astype(float)
    ld = sparse.load_npz(lex / 'ld.npz').tocsr()[ids]
    b = (lq @ ld.T).toarray() * info['summary']['alpha']
    h = (q.astype(float) @ docs.T).toarray() + b
    z['selected'] = lookup(ids, z['selected'], start)
    return z, h, docs, b, tv, dense[teacher].astype(float)


def replace(q, ids, wrong, opponent, selected, h, docs, b, tv, dv):
    background, true, placebo = [], [], []
    for i, m, ref, chosen in zip(ids, wrong, opponent, selected, strict=True):
        scale = .1 * np.sqrt(np.mean(h[i, ref] ** 2))
        x = q[i:i + 1]
        d = docs[chosen]
        contrib = d[:, x.indices].toarray() * x.data
        table = np.column_stack([h[i, chosen], contrib]) / scale
        # Nonzero witness, independent of teacher or training.
        move = np.linspace(-.1, .1, len(x.data))
        moved = x.astype(float)
        moved.data *= 1. + move
        direct = (moved @ d.T).toarray()[0] + b[i, chosen]
        np.testing.assert_allclose(table @ np.r_[1., move], direct / scale, atol=1.e-10, rtol=0.)
        background.append(table)
        y = tv[[i, m]] @ dv[chosen].T
        true.append(y[0])
        placebo.append(y[1])
    return np.stack(background), standard(np.stack(true)), standard(np.stack(placebo))


def experiment(out):
    root, src, pin = verified('w8501', EXPAND)
    check(src['parent'] == WEMM and src['slates'] == SLATES, 'Teacher origin')
    key, old = restore()
    check(key == ANCHOR, 'Anchor')
    sem, rows, known, views, split = load()
    np.testing.assert_array_equal(old['fold'], split['fold'])
    scores, docs, _, dense = bank(rows, sem)
    z, h, doc, b, tv, dv = candidates(rows, root, src['summary']['added'], sem)
    np.testing.assert_allclose(h[:, :scores.shape[1]], scores, atol=1.e-12, rtol=0.)
    np.testing.assert_allclose(tv @ dv[:scores.shape[1]].T, dense[:, :, 0], atol=1.e-12, rtol=0.)
    device()
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)

    def gpu(x):
        return torch.as_tensor(x, dtype=torch.float64, device='cuda')

    token, basis = views['Token']
    raw, files, reports = {}, {}, []
    for k in range(5):
        ids, common = targets(sem, known, split, scores, docs, dense, k)
        selected = pick(z, split['fold'], k)
        wrong = split['wrong_' + str(k)]
        check(np.array_equal(np.sort(wrong), ids) and (wrong != ids).all(), 'Control')
        slate = replace(sem, ids, wrong, split['opponents_' + str(k)], selected, h, doc, b, tv, dv)
        args = tuple(map(gpu, (token[ids], basis[ids], *common[:3], *slate)))
        anchor = gpu(old['Human_' + str(k)])
        results = {}
        for name, mode in ARMS.items():
            w, trace, stats = solve(mode, args, anchor)
            tag = name + '_' + str(k)
            raw[tag] = w.cpu().numpy()
            raw['path_' + tag] = trace
            results[name] = stats
        reports.append(results)
        print('Completed training fold', k, len(ids), flush=True)
    chunk(out, files, 'matrices.npz', fold=split['fold'], group=split['group'], **raw)
    guard = all(v['human'] <= 1.e-10 for report in reports for v in report.values())
    return dict(parent=pin, anchor=key, fits=reports, files=files, torch=torch.__version__, model_seed=SEED,
                summary=dict(ready=guard, fits=len(reports) * len(ARMS), peak=torch.cuda.max_memory_allocated(),
                             peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


if __name__ == '__main__':
    offline()
    run(FIT, experiment, gpu=True)
