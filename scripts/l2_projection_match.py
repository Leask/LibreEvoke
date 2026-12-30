"""Read-only CPU falsification of a realized-mass confound on L2.75 FIT."""

import hashlib
import json
import os
import resource
import time

import numpy as np

from l1_encode import check, digest
from l2_answer_metrics import metrics, reference
from l2_fiqa_run import CODE, parent
from l2_guard_eval import FIELDS, target
from l2_projection import ARMS
from l2_projection_trace import PRIOR, SEED

RETRIEVAL = '965b97618b7d0bf736d46900ff4b676839cf7d48302dc84c1287f3717ea76871'
REFS = ('Hybrid', 'Human', 'Wrong', 'Mean', 'Scramble', 'Reverse')


def mass(w, delta):
    return (w * abs(delta)).sum(1) / (2. * w.sum(1))


def match(w, shifts):
    check(w.min() > 0. and np.isfinite(w).all(), 'Weights')
    sizes = {}
    for k in ARMS:
        v = shifts[k]
        check(v.shape == w.shape and np.max(abs(v)) <= .5 + 1.e-10, 'Direction')
        np.testing.assert_allclose((v * w).sum(1), 0., rtol=0., atol=1.e-12)
        sizes[k] = mass(w, v)
    budget = np.minimum.reduce(list(sizes.values()))
    matched = {}
    for k, s in sizes.items():
        ratio = np.divide(budget, s, out=np.zeros_like(s), where=s > 0.)
        check(np.all((ratio >= 0.) & (ratio <= 1.)), 'Extrapolation')
        matched[k] = shifts[k] * ratio[:, None]
    matched['Reverse'] = -matched['Token']
    for v in matched.values():
        np.testing.assert_allclose(mass(w, v), budget, rtol=0., atol=1.e-12)
        np.testing.assert_allclose((v * w).sum(1), 0., atol=1.e-12)
    return matched, budget, sizes


def compare(groups, original, scores):
    n = np.bincount(groups)
    draws = np.random.default_rng(SEED).integers(len(n), size=(4096, len(n)))
    den = n[draws].sum(1)
    result = {}
    for k in REFS:
        item = result[k] = {}
        for j, name in enumerate(FIELDS):
            v = scores['Token'][:, j] - scores[k][:, j]
            dist = np.bincount(groups, weights=v)[draws].sum(1) / den
            record = dict(mean=float(v.mean()), ci=np.quantile(dist, [.025, .975]).tolist())
            if k != 'Reverse':
                x = original['Token'][:, j] - scores['Token'][:, j]
                y = scores[k][:, j] - original[k][:, j]
                np.testing.assert_allclose(x + v + y, original['Token'][:, j] - original[k][:, j], atol=1.e-12)
                record.update(token_extra=float(x.mean()), control_trim=float(y.mean()))
            item[name] = record
    return result


def replay(q, index, truth):
    rows = []
    for a in range(0, len(truth), 16):
        slab = (q[a:a + 16] @ index.T).toarray()
        for i, row in enumerate(slab, a):
            y = metrics(row, *truth[i])
            if i < 32:
                np.testing.assert_allclose(y, reference(row, *truth[i]), atol=1.e-12, rtol=0.)
            rows.append(y[[0, 1, 2, 5]])
    return np.stack(rows)


def experiment():
    start = time.monotonic()
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '-1', 'CPU only')
    folder, source = parent('p7503', RETRIEVAL)
    check(source['reference'] == PRIOR and source['summary']['advance'], 'Prior')
    for k, h in source['code'].items():
        check(digest(CODE / k) == h, 'Source drift ' + k)
    q, index, truth, _, _ = target()
    mask = q.indices < 32768
    np.testing.assert_array_equal(np.add.reduceat(mask, q.indptr[:-1]), np.full(531, 64))
    w = q.data[mask].astype(float).reshape(531, 64)
    with np.load(folder / 'retrieval.npz', allow_pickle=False) as z:
        groups = z['group']
        shifts, budget, sizes = match(w, {k: z['shift_' + k] for k in ARMS})
        visits = z['work_Token']
        original = {k: z[k][:, :4] for k in (*ARMS, 'Hybrid')}
    check(len(set(groups)) == 243, 'Groups')
    df = np.diff(index.indptr).astype('i8')
    index = index.astype(float)
    scores = {}
    for name, v in dict(Hybrid=np.zeros_like(w), **shifts).items():
        x = q.astype(float)
        x.data[mask] *= 1. + v.ravel()
        check(x.data.min() > 0., 'Support')
        np.testing.assert_array_equal(x.astype(bool).astype('i8') @ df, visits)
        scores[name] = replay(x, index, truth)
        if name == 'Hybrid':
            np.testing.assert_allclose(scores[name], original[name], atol=1.e-12, rtol=0.)
    diffs = compare(groups, original, scores)
    direction = all(diffs[k]['ndcg']['ci'][0] > 0. for k in REFS)
    magnitude = all(diffs[k]['ndcg']['mean'] >= (.005 if k == 'Hybrid' else .002)
                    for k in REFS if k != 'Reverse')
    recall = all(diffs[k]['recall']['ci'][0] >= -.002 for k in REFS if k != 'Reverse')
    return dict(parent=RETRIEVAL, seed=SEED, rows=len(w), groups=len(set(groups)),
                code={p.name: digest(p) for p in CODE.iterdir() if p.is_file()},
                budget=float(budget.mean()), no_move=int(sum(budget == 0.)),
                minimum={k: int(sum(v == budget)) for k, v in sizes.items()},
                means={k: dict(zip(FIELDS, v.mean(0).tolist(), strict=True)) for k, v in scores.items()},
                differences=diffs, summary=dict(direction=direction, magnitude=magnitude, recall=recall),
                table_sha={k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in scores.items()},
                seconds=time.monotonic() - start, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    print(json.dumps(experiment(), allow_nan=False, sort_keys=True))
