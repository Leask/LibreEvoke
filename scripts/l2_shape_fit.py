"""Fit five sets of coefficients without reading held retrieval results."""

import resource

import numpy as np

from l1_encode import check
from l2_bn_supply import load
from l2_depth_extract import source
from l2_depth_kd import design
from l2_depth_student import bank, frozen
from l2_evidence_supply import norm
from l2_fiqa_run import parent, run
from l2_shape import ARMS, fit, losses, partition
from l2_sw_supply import aliases, article
from l2_teacher_panel import SOURCE, chunk, offline, reassigned

PREV = '6fac009e0aabed7267e177165b39fe09768e0c895fd8c07151552ce50e94ea03'
STAGE = 'L2.74a-angular-training'


def population(texts, rows):
    folder, _ = parent('j6611', SOURCE)
    _, docs, _ = load(folder)
    order = list(docs)
    selected = [order[k] for k in rows['docid']]
    keys, pages, known = [], [], []
    for i, text in enumerate(texts):
        pos = np.flatnonzero(rows['owner'] == i)
        ids = rows['take'][pos]
        known.append((ids, rows['grade'][pos]))
        incidence = {('question', norm(text))}
        pages.append({article(selected[k]) for k in ids})
        for k in ids:
            incidence.update(aliases(selected[k], docs))
        keys.append(incidence)
    fold, group = partition(keys)
    check(len(set(group)) >= 30 and np.bincount(fold).min() >= 32, 'Group support')
    return fold, group, pages, known


def train_sets(take, known, split):
    allowed = np.unique(np.concatenate([known[j][0] for j in take]))
    excluded = np.unique(np.concatenate([known[j][0] for j in split]))
    check(len(np.intersect1d(allowed, excluded)) == 0, 'Shared document')
    return allowed


def ranked(scores, allowed, own):
    pool = np.setdiff1d(allowed, own, assume_unique=True)
    check(len(pool) >= 32 and np.all(np.diff(pool) > 0), 'Bank support')
    return pool[np.argsort(-scores[pool], kind='stable')[:32]]


def cases(train, ids, swap, known, q, d, h, x, teacher):
    pairs, scores, jac, truth, other, opponents = [], [], [], [], [], []
    for i, mis in zip(train, swap, strict=True):
        own, grades = known[i]
        top = ranked(h[i], ids, own)
        opponents.append(top)
        ix = np.r_[top, own]
        row = q[i:i + 1].astype(float)
        xx = x[q.indptr[i]:q.indptr[i + 1]]
        a = d[ix][:, row.indices] @ (row.data[:, None] * xx)
        t = np.column_stack([teacher[i, top], teacher[mis, top]])
        p, _ = design(h[i, ix], a, grades, t)
        pairs.append(p)
        scale = .1 * np.sqrt(np.mean(h[i, top] ** 2))
        scores.append(h[i, top] / scale)
        jac.append(a[:32] / scale)
        truth.append(t[:, 0])
        other.append(t[:, 1])
    return (pairs, *map(np.stack, (scores, jac, truth, other))), np.stack(opponents)


def train(out):
    _, previous = parent('d7302', PREV)
    texts, q, rows = source()
    x, depth = frozen(rows, q)
    check(previous['parent'] == depth, 'Extraction')
    h, d, _, dense = bank(rows, q)
    fold, group, pages, known = population(texts, rows)
    weights = {name: [] for name in ARMS}
    evidence, report, files = {}, [], {}
    for k in range(5):
        learn = np.flatnonzero(fold != k)
        held = np.flatnonzero(fold == k)
        allowed = train_sets(learn, known, held)
        alias, _ = reassigned([texts[i] for i in learn], [pages[i] for i in learn])
        swap = learn[alias]
        args, top = cases(learn, allowed, swap, known, q, d, h, x, dense[:, :, 0])
        evidence['opponents_' + str(k)] = top
        evidence['wrong_' + str(k)] = swap
        functions = losses(*args)
        stats = {}
        for name in ARMS:
            beta, stats[name] = fit(*functions, name)
            weights[name].append(beta)
        report.append(dict(held=len(held), train=len(learn), bank=len(allowed), pairs=sum(map(len, args[0])),
                           arms=stats))
        print('Fitted', k, len(learn), len(allowed), flush=True)
    chunk(out, files, 'weights.npz', **{k: np.stack(v) for k, v in weights.items()}, **evidence, fold=fold, group=group)
    return dict(parent=PREV, files=files, folds=report, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                summary=dict(groups=len(set(group)), largest=int(np.bincount(group).max()),
                             held=np.bincount(fold).tolist()))


if __name__ == '__main__':
    offline()
    run(STAGE, train)
