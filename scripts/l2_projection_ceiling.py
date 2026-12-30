"""Pair certificates for the actual L2.75 source problem and retrieval."""

import fcntl
import json
import os
from pathlib import Path
import resource
import time

import numpy as np

from l1_encode import check, digest
from l2_depth_student import bank
from l2_fiqa_run import CODE, parent
from l2_guard_eval import target
from l2_projection_bounds import NAMES, TOL, ceiling, decide, margins, opportunity, summarize
from l2_projection_budget import KEYS, outcome
from l2_projection_fit import load
from l2_projection_match import RETRIEVAL
from l2_projection_reduce import fingerprint
from l2_teacher_panel import offline

BASE = {
    'Token': '639ea775372fe661068b96660ea3097cdb7f8d14a71c5118daa0ee92e5c88a0f',
    'Hybrid': '801af8daace382565d95c7447985c6e2982b871e194174779b3463fa43409e69',
}


def rivals(s, positive):
    x = s.copy()
    x[positive] = -np.inf
    floor = np.partition(x, -100)[-100]
    high = np.flatnonzero(x > floor)
    ties = np.flatnonzero(x == floor)
    return np.r_[high, ties[:100 - len(high)]]


def examine(i, scores, updated, docs, gold, keys, w, h, e, shift, teacher):
    ids, grades, _ = gold
    pos, neg = np.flatnonzero(grades == 3), np.flatnonzero(grades == 1)
    a, b = np.repeat(pos, len(neg)), np.tile(neg, len(pos))
    count = len(a)
    positive = ids[pos]
    other = rivals(scores, positive)
    check(not np.intersect1d(positive, other).size, 'Positive rival')
    if i < 32:
        ordered = np.argsort(-scores, kind='stable')
        np.testing.assert_array_equal(np.sort(other), np.sort(ordered[~np.isin(ordered, positive)][:100]))
    take = np.r_[ids, other]
    impacts = docs[take][:, keys].toarray().astype(float)
    left = np.r_[a, np.repeat(pos, 100)]
    right = np.r_[b, np.tile(len(ids) + np.arange(100), len(pos))]
    d = impacts[left] - impacts[right]
    old, now = [v[take[left]] - v[take[right]] for v in (scores, updated)]
    np.testing.assert_allclose(old + d @ (w * shift), now, atol=TOL, rtol=0.)
    best = margins(w, e, h, old, d, now, i < 32)
    forced = (best[count:] < -TOL).reshape(len(pos), 100, len(NAMES)).sum(1)
    limit = ceiling(forced)
    gap = teacher[a] - teacher[b]
    bad = opportunity(old[:count], now[:count], gap, best[:count])
    truth = old[:count] > TOL
    damage = np.array([count, truth.sum(), np.sum(truth & (now[:count] < -TOL)),
                       np.sum(old[:count] < -TOL), np.sum(gap > TOL)])
    return bad, damage, limit, forced


def experiment():
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '-1', 'CPU only')
    t = time.monotonic()
    root, source = parent('p7503', RETRIEVAL)
    code = {p.name: digest(p) for p in CODE.iterdir() if p.is_file()}
    for k, sig in source['code'].items():
        check(code[k] == sig, 'Provenance')
    sem, rows, _, views, split = load()
    _, _, _, dense = bank(rows, sem)
    h, e = views['Token']
    q, index, labels, _, key = target()
    check(len(labels) == 531 and index.shape[0] == 297265, 'Background')
    docs, transpose = index.tocsr(), index.astype(float).T
    x = q.astype(float)
    pick = x.indices < KEYS
    np.testing.assert_array_equal(x.indices[pick], sem.indices)
    np.testing.assert_array_equal(x.data[pick], sem.data)
    w, keys = x.data[pick].reshape(-1, 64), sem.indices.reshape(-1, 64)
    with np.load(root / 'retrieval.npz', allow_pickle=False) as prior:
        shift = prior['shift_Token']
        np.testing.assert_array_equal(split['group'], prior['group'])
        control = {name: prior[name][:, :4] for name in BASE}
    token = x.copy()
    token.data[pick] *= 1. + shift.ravel()
    buckets, harm, limits, counts = [], [], [], []
    values = {name: [] for name in BASE}
    for start in range(0, len(labels), 16):
        stop = min(start + 16, len(labels))
        scores, new = [(u[start:stop] @ transpose).toarray() for u in (x, token)]
        for i, (s, r) in enumerate(zip(scores, new, strict=True), start):
            gold = labels[i]
            local = rows['take'][rows['owner'] == i]
            np.testing.assert_array_equal(rows['docid'][local], gold[0])
            teacher = dense[i, local, 0]
            a, b, c, d = examine(i, s, r, docs, gold, keys[i], w[i], h[i], e[i], shift[i], teacher)
            for name, score in [('Token', r), ('Hybrid', s)]:
                y = outcome(score, gold, i < 32)
                check(np.all(y[:2] <= c[0] + TOL), 'Witness bound')
                values[name].append(y)
            buckets.append(a)
            harm.append(b)
            limits.append(c)
            counts.append(d)
        if stop in (32, 256, len(labels)):
            for name in BASE:
                np.testing.assert_allclose(values[name], control[name][:stop], rtol=0., atol=1.e-12)
    check(all(fingerprint([np.stack(v)]) == BASE[k] for k, v in values.items()), 'Baseline')
    table, forced = np.stack(limits), np.vstack(counts)
    total = np.sum(harm, axis=0)
    check(total[0] == 5113 and len(forced) == 961, 'Coverage')
    report = summarize(np.stack(buckets))
    return dict(parent=RETRIEVAL, index=key, code=code, rows=len(labels), controls=BASE,
                pairs=dict(zip(('count', 'correct', 'damaged', 'wrong', 'teacher_correct'), total.tolist())),
                opportunities=report, summary=decide(report), order=NAMES,
                ceiling=table.mean(axis=0).tolist(), impossible10=(forced >= 10).sum(0).tolist(),
                impossible100=(forced >= 100).sum(0).tolist(), positives=len(forced),
                result_sha=fingerprint([np.stack(buckets), np.stack(harm), table, forced]),
                seconds=time.monotonic() - t, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    with Path(__file__).open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        offline()
        print(json.dumps(experiment(), sort_keys=True, allow_nan=False))
