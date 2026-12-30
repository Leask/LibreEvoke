"""Evaluate the spectral projection on held folds of the exposed FIT bank."""

import json
import resource

import numpy as np

from l1_encode import check, digest
from l2_answer_metrics import metrics, reference
from l2_depth_student import bank
from l2_fiqa_run import CODE, ROOT, parent, run
from l2_guard_eval import target
from l2_projection import ARMS
from l2_projection_fit import TAP, TRAIN, load
from l2_projection_trace import PRIOR, SEED
from l2_shape import BASES, FIELDS, concordance
from l2_shape_fit import PREV
from l2_teacher_panel import chunk, offline


FIT = 'p7502'
REFS = ('Hybrid', 'Semantic', 'Human', 'Wrong', 'Mean', 'Scramble', 'Shape')


def restore():
    sig = json.loads((ROOT / 'results' / FIT / 'done.json').read_text())['receipt']
    folder, stats = parent(FIT, sig)
    check(stats['parent'] == TAP and stats['stage'] == TRAIN, 'Training manifest')
    for name, h in stats['code'].items():
        check(digest(CODE / name) == h, 'Changed file ' + name)
    with np.load(folder / 'matrices.npz', allow_pickle=False) as z:
        return sig, dict(z)


def movement(name, views, fold, weights, raw):
    """Compile W into atom directions; the training graph transforms tokens."""
    h, e = views.get(name, views['Token'])
    shifts = np.empty_like(weights)
    for k in range(5):
        v = raw[name + '_' + str(k)]
        check(np.linalg.norm(v, ord=2) <= .25 + 1.e-10, 'Spectral')
        ids = fold == k
        z = ((e[ids] @ v) * h[ids]).sum(2)
        w = weights[ids]
        shifts[ids] = z - ((z * w).sum(1) / w.sum(1))[:, None]
    check(np.abs(shifts).max() <= .5 + 1.e-10, 'Range')
    np.testing.assert_allclose((shifts * weights).sum(1), 0., atol=1.e-12)
    return shifts


def describe(scores, group):
    gen = np.random.default_rng(SEED)
    sizes = np.bincount(group)
    draws = gen.integers(len(sizes), size=(4096, len(sizes)))
    den = sizes[draws].sum(1)
    result = {}
    for ref in REFS + ('Lexical',):
        item = result[ref] = {}
        for field, v in zip(FIELDS, (scores['Token'] - scores[ref]).T, strict=True):
            samples = np.bincount(group, weights=v)[draws].sum(1) / den
            item[field] = dict(mean=float(v.mean()), ci=np.quantile(samples, [.025, .975]).tolist(),
                               better=int((v > 1.e-9).sum()), worse=int((v < -1.e-9).sum()))
    return result


def qualify(stats):
    ranking = all(stats[k]['ndcg']['mean'] >= (.005 if k in REFS[:2] else .002)
                  and stats[k]['ndcg']['ci'][0] > 0. for k in REFS)
    recall = all(stats[k]['recall']['ci'][0] >= -.002 for k in REFS)
    return dict(ranking=ranking, recall=recall, advance=ranking and recall)


def check_rows(rows, model, views, name, shifts, semantic, scores, docs, dense, opponents):
    """Materialize just the score changes used as witnesses. No feedback."""
    weights = semantic.data.reshape(-1, 64).astype(float)
    losses, bank_order, expected = [], [], []
    h, e = views.get(name, views['Token'])
    for i, top in enumerate(opponents):
        w = model[name + '_' + str(model['fold'][i])]
        u = (h[i] @ w.T * e[i]).sum(1)
        u -= np.average(u, weights=weights[i])
        np.testing.assert_allclose(u, shifts[i], atol=1.e-12, rtol=0.)
        own = rows['owner'] == i
        ids, grade = rows['take'][own], rows['grade'][own]
        all_ids = np.r_[top, ids]
        d = docs[all_ids][:, semantic[i:i + 1].indices]
        change = d @ (weights[i] * u)
        old = scores[i, all_ids]
        new = old + change
        bank_order.append(concordance(new[:32], dense[i, top, 0]))
        scale = .1 * np.sqrt(np.mean(old[:32] ** 2))
        a, b = np.where(grade[:, None] > grade)
        losses.append([np.logaddexp(0., (v[b + 32] - v[a + 32]) / scale).mean() for v in (old, new)])
        expected.append((rows['docid'][all_ids], old, change))
    return np.stack(losses), bank_order, expected


def retrieve(value, index, labels, order, expected, baseline):
    result = []
    for a in range(0, len(labels), 16):
        slab = (value[a:a + 16] @ index.T).toarray()
        for i, row in enumerate(slab, a):
            ids, original, change = expected[i]
            # L2.71 uses FP32 lexical queries, the training bank scales lexical products in FP64.
            np.testing.assert_allclose(baseline[i], original, atol=1.e-12, rtol=1.e-7)
            np.testing.assert_allclose(row[ids], baseline[i] + change, rtol=0., atol=1.e-12)
            y = metrics(row, *labels[i])
            if i < 32:
                np.testing.assert_allclose(y, reference(row, *labels[i]), atol=1.e-12, rtol=0.)
            result.append(np.r_[y[[0, 1, 2, 5]], order[i]])
    return np.stack(result)


def experiment(out):
    sig, model = restore()
    semantic, rows, _, views, split = load()
    np.testing.assert_array_equal(model['fold'], split['fold'])
    H, docs, _, dense = bank(rows, semantic)
    base, _ = parent('d7302', PREV)
    with np.load(base / 'fit.npz', allow_pickle=False) as z:
        opponents = z['bank']
    ref, metadata = parent('a7402', PRIOR)
    with np.load(ref / 'retrieval.npz', allow_pickle=False) as z:
        tables = {key: z[key] for key in BASES + ('Shape',)}
        visits = z['work_Hybrid']
        np.testing.assert_array_equal(split['fold'], z['fold'])
        np.testing.assert_array_equal(split['group'], z['group'])
    q, index, labels, _, _ = target()
    mask = q.indices < 32768
    np.testing.assert_array_equal(q.indices[mask], semantic.indices)
    np.testing.assert_array_equal(q.data[mask], semantic.data)
    df = np.diff(index.indptr).astype('i8')
    weights = semantic.data.reshape(-1, 64).astype(float)
    files, raw, effects = {}, {}, {}
    baseline = None
    for name in ARMS:
        shifts = movement(name, views, split['fold'], weights, model)
        value = q.astype(float)
        value.data[mask] *= 1. + shifts.ravel()
        check(value.data.min() > 0., 'Positive')
        raw['work_' + name] = value.astype(bool).astype('i8') @ df
        np.testing.assert_array_equal(visits, raw['work_' + name])
        loss, order, expected = check_rows(rows, model, views, name, shifts, semantic, H, docs, dense, opponents)
        if baseline is None:
            csr = index.tocsr()
            baseline = [(q[i:i + 1].astype(float) @ csr[ids].T).toarray()[0]
                        for i, (ids, _, _) in enumerate(expected)]
            del csr
        tables[name] = retrieve(value, index, labels, order, expected, baseline)
        raw['held_' + name] = loss
        raw['shift_' + name] = shifts
        moved = (np.abs(shifts) * weights).sum(1) / (2. * weights.sum(1))
        effects[name] = dict(held=float(np.diff(loss, axis=1).mean()), moved=float(moved.mean()))
        print('Verified', name, len(order), flush=True)
    differences = describe(tables, split['group'])
    chunk(out, files, 'retrieval.npz', **raw, **tables, fold=split['fold'], group=split['group'])
    means = {k: dict(zip(FIELDS, v.mean(0).tolist(), strict=True)) for k, v in tables.items()}
    return dict(parent=sig, reference=PRIOR, bootstrap_seed=SEED, files=files, effects=effects, means=means,
                differences=differences, costs=metadata['costs']['Hybrid'], summary=qualify(differences),
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    offline()
    run('L2.75c-full-retrieval', experiment)
