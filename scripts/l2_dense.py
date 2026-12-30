"""L2.2d: pure cosine and lexical controls on fixed judged lists."""

import numpy as np

from l2_budget import calibrate
from l2_metrics import delta, evaluate


def units(rows):
    lengths = np.linalg.norm(rows, axis=1, keepdims=True)
    if not np.isfinite(lengths).all() or not (lengths > 0.).all():
        raise ValueError('Bad embedding')
    return rows / lengths


def cosine(q, d, sizes):
    if (len(q) != len(sizes) or len(d) != sizes.sum() or not (sizes > 0).all()
            or q.ndim != 2 or d.ndim != 2 or q.shape[1] != d.shape[1]):
        raise ValueError('Dense alignment')
    for matrix in (q, d):
        if not np.allclose(np.linalg.norm(matrix, axis=1), 1., atol=1.e-5):
            raise ValueError('Expected unit vectors')
    return np.einsum('ij,ij->i', np.repeat(q, sizes, axis=0), d)


def blend(dense, lex, grade, sizes, fit):
    if not 0 < fit < len(sizes) or dense.shape != lex.shape or len(lex) != sizes.sum():
        raise ValueError('Split')
    stop = int(sizes[:fit].sum())
    # b01's API also measures the scale of an English reference not used in NNLS.
    scores = dict(english=dense[:stop], matched=dense[:stop], lexical=lex[:stop])
    params = calibrate(scores, grade[:stop], sizes[:fit])
    scale = params['scale']
    mixed = dense / scale['matched'] + params['alpha'] * lex / scale['lexical']
    return mixed, dict(dense=scale['matched'], lexical=scale['lexical'], alpha=params['alpha'])


def coverage(ref, alternatives, grade, sizes):
    if (len(ref) != sizes.sum() or ref.shape != grade.shape
            or any(v.shape != ref.shape for v in alternatives.values())
            or not all(np.isfinite(v).all() for v in [ref, *alternatives.values()])):
        raise ValueError('Invalid paired scores')
    hits = {k: [] for k in [*alternatives, 'teacher_and_dense', 'teacher_not_dense']}
    total = 0
    for end, n in zip(sizes.cumsum(), sizes):
        s = slice(end - n, end)
        g, z = grade[s], ref[s]
        i, j = np.where((g[:, None] > g) & (z[:, None] <= z))
        if not i.size:
            continue
        total += len(i)
        correct = {k: v[s][i] > v[s][j] for k, v in alternatives.items()}
        correct['teacher_and_dense'] = correct['teacher'] & correct['dense']
        correct['teacher_not_dense'] = correct['teacher'] & ~correct['dense']
        for k, v in correct.items():
            hits[k].append(v.mean())
    if not total:
        raise ValueError('No eligible errors')
    gain = delta(np.array(hits['teacher']), np.array(hits['blank']))
    count = len(hits['teacher'])
    return dict(lists=count, pairs=total, fractions={k: float(np.mean(v)) for k, v in hits.items()},
                teacher_vs_blank=gain, allow_counterfactual=count >= 128 and gain['ci'][0] > 0.)


def compare(scores, grade, sizes):
    metrics, ranks = {}, {}
    for name, v in scores.items():
        ndcg, strict = evaluate(v, grade, sizes).T
        ranks[name] = ndcg
        metrics[name] = [float(ndcg.mean()), float(np.nanmean(strict))]
    gaps = {a + '-' + b: delta(ranks[a], ranks[b])
            for b in ('dense', 'dense_mix') for a in scores if a != b}
    return dict(metrics=metrics, gaps=gaps)
