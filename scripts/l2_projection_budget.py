"""Retained ranking and exact competition decomposition on Bengali FIT."""

import hashlib
import json
import os
import resource
import time

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l2_answer_metrics import metrics, reference
from l2_fiqa_run import CODE, parent
from l2_guard_eval import FIELDS, target
from l2_projection_match import RETRIEVAL

SEED = 27701
KEYS = 32768


def trim(rows, limit=96):
    """Canonical CSR ties are already in increasing atom ID order."""
    check(limit > 0 and rows.format == 'csr' and rows.has_canonical_format, 'Layout')
    check(np.isfinite(rows.data).all() and np.min(rows.data) > 0., 'Impact')
    out = rows.copy()
    sizes = np.diff(out.indptr)
    for j in np.flatnonzero(sizes > limit):
        row = out.data[out.indptr[j]:out.indptr[j + 1]]
        row[np.argsort(-row, kind='stable')[limit:]] = 0.
    out.eliminate_zeros()
    np.testing.assert_array_equal(np.diff(out.indptr), np.minimum(sizes, limit))
    return out


def budget(q, index):
    df = np.diff(index.indptr).astype('i8')
    visits = q.astype(bool).astype('i8') @ df
    return visits, dict(postings=index.nnz, semantic=int(index.indptr[KEYS]),
                        mean=float(visits.mean()), p95=float(np.percentile(visits, 95)))


def outcome(row, gold, verify):
    value = metrics(row, *gold)
    if verify:
        np.testing.assert_allclose(value, reference(row, *gold), rtol=0., atol=1.e-12)
    return value[[0, 1, 2, 5]]


def decompose(full, cut, gold, verify):
    check(np.all(full >= cut), 'Score increased under removal')
    pos = gold[0][gold[1] == 3]
    a = outcome(full, gold, verify)
    b = outcome(cut, gold, verify)
    old, new = full[pos], cut[pos]
    full[pos], cut[pos] = new, old
    try:
        p = outcome(full, gold, verify)
        n = outcome(cut, gold, verify)
    finally:
        full[pos], cut[pos] = old, new
    loss = ((p - a) + (b - n)) * .5
    saved = ((n - a) + (b - p)) * .5
    np.testing.assert_allclose(loss + saved, b - a, rtol=0., atol=1.e-12)
    check(loss[:2].max() <= 1.e-12 and saved[:2].min() >= -1.e-12, 'Counterfactual')
    return a, b, loss, saved


def interval(delta, groups, draws):
    counts = np.bincount(groups)[draws].sum(1)
    result = {}
    for name, row in zip(FIELDS, delta.T, strict=True):
        v = np.bincount(groups, weights=row)[draws].sum(1) / counts
        result[name] = dict(mean=float(row.mean()), ci=np.quantile(v, [.025, .975]).tolist(),
                            wins=int(sum(row > 1.e-9)), losses=int(sum(row < -1.e-9)))
    return result


def decide(stats, cost, survival):
    keep = all(stats['TokenCut'][k]['ci'][0] >= -.002 for k in ('ndcg', 'recall'))
    gain = all(stats[k]['ndcg']['mean'] >= .005 and stats[k]['ndcg']['ci'][0] > 0.
               and stats[k]['recall']['ci'][0] >= -.002 for k in ('Cross', 'Compact'))
    cheaper = all(cost['D96'][k] <= .9 * cost['D192'][k] for k in ('postings', 'mean', 'p95'))
    advance = gain and keep and cheaper
    refit = not advance and stats['Compact']['ndcg']['ci'][0] > 0. and survival > .99
    return dict(retained=keep, improved=gain, cheaper=cheaper, advance=advance, refit=refit)


def evaluate(q, index, truth, delta):
    cut = trim(index[:, :KEYS].tocsr())
    compact = sparse.hstack((cut, index[:, KEYS:]), format='csc')
    check(compact.has_canonical_format, 'Canonical index')
    del cut
    q = q.astype(float)
    token = q.copy()
    token.data[token.indices < KEYS] *= 1. + delta.ravel()
    check(token.data.min() > 0., 'Empty')
    visits, original = budget(q, index)
    reduced, trimmed = budget(token, compact)
    check((visits >= reduced).all(), 'Visit increase')
    cost = dict(D192=original, D96=trimmed)
    a, b = index.astype(float).T, compact.astype(float).T
    semantic = a[:KEYS], b[:KEYS]
    parts = {k: [] for k in ('Hybrid192', 'Hybrid96', 'Token192', 'Token96', 'Damage', 'Relief')}
    for name, x in [('Hybrid', q), ('Token', token)]:
        cover = np.zeros(5, dtype='i8')
        contacts = []
        for start in range(0, len(truth), 16):
            slab = x[start:start + 16]
            first, second = [(slab @ view).toarray() for view in (a, b)]
            if name == 'Token':
                left, right = [(slab[:, :KEYS] @ v).toarray() for v in semantic]
                contacts.extend(zip(np.count_nonzero(first, axis=1), np.count_nonzero(second, axis=1), strict=True))
            for j, (u, v) in enumerate(zip(first, second, strict=True)):
                i = start + j
                gold = truth[i]
                if name == 'Token':
                    full, small, harm, relief = decompose(u, v, gold, i < 32)
                    parts['Damage'].append(harm)
                    parts['Relief'].append(relief)
                    pos = gold[0][gold[1] == 3]
                    cover += [len(pos), *(np.count_nonzero(y[pos]) for y in (u, v, left[j], right[j]))]
                else:
                    full, small = (outcome(y, gold, i < 32) for y in (u, v))
                parts[name + '192'].append(full)
                parts[name + '96'].append(small)
    for name, values in zip(cost, np.asarray(contacts).T, strict=True):
        cost[name]['mean_documents'] = float(values.mean())
    return {k: np.stack(v) for k, v in parts.items()}, visits, cost, cover.tolist()


def experiment():
    start = time.monotonic()
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '-1', 'CPU only')
    folder, source = parent('p7503', RETRIEVAL)
    check(source['summary']['advance'], 'Source')
    for k, h in source['code'].items():
        check(digest(CODE / k) == h, 'Source drift ' + k)
    q, index, truth, _, _ = target()
    np.testing.assert_array_equal(np.add.reduceat(q.indices < KEYS, q.indptr[:-1]), np.full(531, 64))
    with np.load(folder / 'retrieval.npz', allow_pickle=False) as z:
        groups = z['group']
        check(len(set(groups)) == 243 and len(truth) == 531, 'Cohort')
        y, visits, costs, cover = evaluate(q, index, truth, z['shift_Token'])
        np.testing.assert_array_equal(z['work_Token'], visits)
        for k in ('Hybrid', 'Token'):
            np.testing.assert_allclose(y[k + '192'], z[k][:, :4], rtol=0., atol=1.e-12)
    changes = dict(Full=y['Token192'] - y['Hybrid192'], Compact=y['Token96'] - y['Hybrid96'],
                   TokenCut=y['Token96'] - y['Token192'], HybridCut=y['Hybrid96'] - y['Hybrid192'],
                   Cross=y['Token96'] - y['Hybrid192'], Damage=y['Damage'], Relief=y['Relief'])
    changes['Interaction'] = changes['Compact'] - changes['Full']
    draws = np.random.default_rng(SEED).integers(243, size=(4096, 243))
    stats = {k: interval(v, groups, draws) for k, v in changes.items()}
    coverage = dict(zip(('total', 'full', 'cut', 'full_semantic', 'cut_semantic'), cover, strict=True))
    return dict(parent=RETRIEVAL, rows=len(truth), groups=len(set(groups)), seed=SEED,
                code={p.name: digest(p) for p in CODE.iterdir() if p.is_file()},
                means={k: dict(zip(FIELDS, v.mean(0).tolist(), strict=True)) for k, v in y.items()},
                table_sha={k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in y.items()},
                summary=decide(stats, costs, cover[2] / cover[1]), coverage=coverage,
                differences=stats, costs=costs, seconds=time.monotonic() - start,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    print(json.dumps(experiment(), sort_keys=True, allow_nan=False))
