"""Evaluate cross-fitted queries by full retrieval, never rerank."""

import json
import resource

import numpy as np

from l1_encode import check, digest
from l2_answer_metrics import metrics, reference
from l2_depth_student import bank, frozen, source
from l2_fiqa_run import CODE, ROOT, parent, run
from l2_guard_eval import target
from l2_shape import ARMS, BASES, FIELDS, SEED, compare, concordance, decide
from l2_shape_fit import PREV, STAGE, population
from l2_teacher_panel import chunk, offline

FIT = 'a7401'
ANCHOR = '00a5dbba620c82c33f9ed491235d76902b6ea20fb1c521a9b5110a7433eac97d'


def load():
    sig = json.loads((ROOT / 'results' / FIT / 'done.json').read_text())['receipt']
    path, info = parent(FIT, sig)
    check(info['stage'] == STAGE and info['parent'] == PREV, 'Origin')
    for k, h in info['code'].items():
        check(digest(CODE / k) == h, 'Code drift: ' + k)
    with np.load(path / 'weights.npz', allow_pickle=False) as raw:
        return sig, dict(raw)


def compile_query(name, q, features, model):
    value = q.astype(float)
    keep = q.indices < 32768
    if name in ARMS:
        repeated = np.repeat(model['fold'], np.diff(q.indptr))[keep]
        updates = np.einsum('ij,ij->i', features, model[name][repeated])
        check(np.max(np.abs(updates)) <= .5000001, 'Magnitude')
        value.data[keep] *= 1. + updates
        np.testing.assert_allclose(value.sum(1), q.astype(float).sum(1), atol=1.e-12, rtol=1.e-12)
        check(value.data.min() > 0., 'Support')
    elif name in ('Semantic', 'Lexical'):
        value.data[~keep if name == 'Semantic' else keep] = 0.
        value.eliminate_zeros()
    return value


def verify_and_orders(rows, semantic, features, model, q):
    """Replay the linear form separately using the teacher bank, not corpus labels."""
    h, docs, b, teachers = bank(rows, semantic)
    base, _ = parent('d7302', PREV)
    with np.load(base / 'fit.npz', allow_pickle=False) as z:
        opponents = z['bank']
    np.testing.assert_array_equal(q.indices[q.indices < 32768], semantic.indices)
    np.testing.assert_array_equal(q.data[q.indices < 32768], semantic.data)
    result = {name: [] for name in BASES + ARMS}
    for i, top in enumerate(opponents):
        known = rows['take'][rows['owner'] == i]
        ids = np.r_[top, known]
        a, end = semantic.indptr[i:i + 2]
        m = docs[ids][:, semantic.indices[a:end]]
        weight = semantic.data[a:end].astype(float)
        x = features[a:end]
        jac = m @ (weight[:, None] * x)
        for name in result:
            score = h[i, ids]
            if name in ARMS:
                beta = model[name][model['fold'][i]]
                score = score + jac @ beta
                direct = m @ (weight * (1. + x @ beta)) + b[i, ids]
                np.testing.assert_allclose(direct, score, atol=1.e-12, rtol=0.)
            elif name == 'Semantic':
                score = m @ weight
            elif name == 'Lexical':
                score = b[i, ids]
            result[name].append(concordance(score[:32], teachers[i, top, 0]))
    return result


def evaluate(out):
    sig, model = load()
    texts, semantic, rows = source()
    features, _ = frozen(rows, semantic)
    fold, group, _, _ = population(texts, rows)
    np.testing.assert_array_equal(group, model['group'])
    np.testing.assert_array_equal(fold, model['fold'])
    q, index, labels, _, _ = target()
    order = verify_and_orders(rows, semantic, features, model, q)
    old, _ = parent('u7102', ANCHOR)
    df = np.diff(index.indptr).astype('i8')
    inverted = index.T
    means, costs, scores, raw, files = {}, {}, {}, {}, {}
    for name in BASES + ARMS:
        value = compile_query(name, q, features, model)
        visits = value.astype(bool).astype('i8') @ df
        if name in ARMS:
            np.testing.assert_array_equal(visits, raw['work_Hybrid'])
        raw['work_' + name] = visits
        result = []
        for a in range(0, len(labels), 16):
            for i, row in enumerate((value[a:a + 16] @ inverted).toarray(), a):
                y = metrics(row, *labels[i])
                if i < 32:
                    np.testing.assert_allclose(y, reference(row, *labels[i]), atol=1.e-12, rtol=0.)
                result.append(np.r_[y[[0, 1, 2, 5]], order[name][i]])
        tab = scores[name] = np.stack(result)
        if name in BASES:
            with np.load(old / 'scores.npz', allow_pickle=False) as z:
                np.testing.assert_allclose(tab[:, :4], z[name], atol=1.e-12, rtol=0.)
                np.testing.assert_array_equal(visits, z['df_' + name])
        means[name] = dict(zip(FIELDS, tab.mean(axis=0).tolist(), strict=True))
        part = {'Semantic': df[:32768], 'Lexical': df[32768:]}.get(name, df)
        costs[name] = dict(mean=float(visits.mean()), p95=float(np.percentile(visits, 95)),
                           postings=int(part.sum()))
        print('Verified full rankings', name, len(tab), flush=True)
    contrasts = compare(scores, group)
    chunk(out, files, 'retrieval.npz', group=group, fold=fold, **scores, **raw)
    return dict(parent=sig, baseline=ANCHOR, bootstrap_seed=SEED, files=files, means=means,
                costs=costs, differences=contrasts, summary=decide(contrasts),
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    offline()
    run('L2.74b-cross-fit', evaluate)
