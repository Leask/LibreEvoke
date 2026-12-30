"""One CPU-only, source-only admission check before any teacher expansion."""

import fcntl
import json
import os
from pathlib import Path
import resource
import time

import numpy as np

from l1_encode import check, digest
from l2_fiqa_run import CODE, parent
from l2_guard_eval import target
from l2_projection_budget import KEYS, outcome
from l2_projection_exposure import changes, credits, exposure, ratios, route
from l2_projection_frontier import HASHES
from l2_projection_match import RETRIEVAL
from l2_projection_mine import mine
from l2_projection_ray import BOX_MOVE, SEED, ray
from l2_projection_reduce import fingerprint
from l2_projection_trace import FOLDS
from l2_teacher_panel import offline, panel


def evaluate(q, docs, full, truth, prior, lists, sides, allowed, bank):
    mask = q.indices < KEYS
    token = prior['shift_Token']
    forward, _ = ray(q.data[mask].reshape(-1, 64), token, BOX_MOVE)
    queries = {}
    for name, shift in [('Token', token), ('Forward', forward), ('Reverse', -forward)]:
        x = q.copy()
        x.data[mask] *= 1. + shift.ravel()
        check(x.data.min() > 0., 'Support')
        queries[name] = x
    metrics = {k: [] for k in HASHES}
    totals = dict(Amplitude=[], Direction=[])
    for start in range(0, len(q.indptr) - 1, 16):
        stop = min(start + 16, len(truth))
        batch = {k: (x[start:stop] @ docs).toarray() for k, x in queries.items()}
        batch['Hybrid'] = full[start:stop]
        for i in range(start, stop):
            ids, grades, _ = truth[i]
            pos = ids[grades == 3]
            for arm, scores in batch.items():
                row = scores[i - start]
                result = outcome(row, truth[i], i < 32)
                np.testing.assert_allclose(credits(row, pos)[0].sum(0), result[:2], atol=1.e-12, rtol=0.)
                metrics[arm].append(result)
            for name, before in [('Amplitude', 'Token'), ('Direction', 'Reverse')]:
                events = changes(batch[before][i - start], batch['Forward'][i - start], ids, pos)
                slates = {k: x[i] for k, x in lists.items()}
                totals[name].append(exposure(events, slates, allowed[sides[i]], bank))
        if stop in (32, 256, len(truth)):
            for k in ('Hybrid', 'Token'):
                np.testing.assert_allclose(np.stack(metrics[k]), prior[k][:stop, :4], atol=1.e-12, rtol=0.)
    check({k: fingerprint([np.stack(v)]) for k, v in metrics.items()} == HASHES, 'Reproduction')
    return {k: np.stack(v) for k, v in totals.items()}


def experiment():
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '-1', 'CPU')
    start = time.monotonic()
    root, src = parent('p7503', RETRIEVAL)
    code = {p.name: digest(p) for p in CODE.iterdir() if p.is_file()}
    for k, h in src['code'].items():
        check(code[k] == h, 'Source drift ' + k)
    raw, index, truth, _, key = target()
    texts, _, data, _ = panel()
    q, docs = raw.astype(float), index.astype(float).T
    full = np.empty((q.shape[0], docs.shape[1]))
    for offset in range(0, len(full), 16):
        full[offset:offset + 16] = (q[offset:offset + 16] @ docs).toarray()
    check(full.shape == (531, 297265) and np.isfinite(full).all(), 'Corpus')
    bank = np.zeros(index.shape[0], dtype=bool)
    bank[data['docid']] = True
    lists, sides, allowed, stats = mine(texts, data, full)
    print('Frozen lists', {k: v['sha'] for k, v in stats.items()}, flush=True)
    ready = time.monotonic()
    with np.load(root / 'retrieval.npz', allow_pickle=False) as prior:
        groups = prior['group']
        check(len(set(groups)) == 243, 'Groups')
        check(not np.any(prior['fold'][:, None] == sides), 'Held side')
        totals = evaluate(q, docs, full, truth, prior, lists, sides, allowed, bank)
    draws = np.random.default_rng(SEED).integers(243, size=(4096, 243))
    report = {k: ratios(v, groups, draws) for k, v in totals.items()}
    return dict(parent=RETRIEVAL, index=key, rows=len(truth), groups=len(set(groups)), seed=SEED,
                code=code, lists=stats, report=report, chosen=route(report), table_sha=HASHES,
                folds=FOLDS, eligible=allowed.sum(1).tolist(), selection_seconds=ready - start,
                totals_sha={k: fingerprint([v]) for k, v in totals.items()},
                seconds=time.monotonic() - start, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    with Path(__file__).open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        offline()
        print(json.dumps(experiment(), sort_keys=True, allow_nan=False))
