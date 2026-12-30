"""Identify where the competition behind full-ranking changes lives."""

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
from l2_projection_match import RETRIEVAL
from l2_projection_ray import BOX_MOVE, SEED, ray
from l2_projection_reduce import fingerprint
from l2_projection_slots import attribute, decision, exchange, slots
from l2_teacher_panel import offline, panel

CONTRAST = dict(Amplitude='Token', Direction='Reverse', Original='Hybrid')
HASHES = {
    'Forward': '6136f790312038583d9d5d9ae22ffce5a205d2be8ac34fc418e0335fddcddd19',
    'Hybrid': '801af8daace382565d95c7447985c6e2982b871e194174779b3463fa43409e69',
    'Reverse': '904d8bbdb05567cea428bb341ea27d6708a545560d12d393eb2e7a79f320349a',
    'Token': '639ea775372fe661068b96660ea3097cdb7f8d14a71c5118daa0ee92e5c88a0f',
}


def evaluate(queries, index, truth, bank, prior):
    docs = index.astype(float).T
    rows = {k: [] for k in queries}
    changes = {k: [] for k in CONTRAST}
    for start in range(0, len(truth), 16):
        stop = min(start + 16, len(truth))
        scores = {k: (q[start:stop] @ docs).toarray() for k, q in queries.items()}
        for i in range(start, stop):
            ranks = {}
            for name, x in scores.items():
                row = x[i - start]
                rows[name].append(outcome(row, truth[i], i < 32))
                ranks[name] = slots(row, *truth[i][:2], bank)
            for name, before in CONTRAST.items():
                after = 'Token' if name == 'Original' else 'Forward'
                endpoints, x = exchange(ranks[before], ranks[after])
                ref = [rows[k][-1][:2] for k in (before, after)]
                np.testing.assert_allclose(endpoints, ref, rtol=0., atol=1.e-12)
                changes[name].append(x)
        if stop in (32, 256, len(truth)):
            for name in ('Hybrid', 'Token'):
                np.testing.assert_allclose(np.stack(rows[name]), prior[name][:stop, :4], rtol=0., atol=1.e-12)
    check({k: fingerprint([np.stack(v)]) for k, v in rows.items()} == HASHES, 'Score drift')
    return {k: np.stack(v) for k, v in changes.items()}


def experiment():
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '-1', 'CPU only')
    start = time.monotonic()
    root, src = parent('p7503', RETRIEVAL)
    code = {p.name: digest(p) for p in CODE.iterdir() if p.is_file()}
    for k, h in src['code'].items():
        check(code[k] == h, 'Source drift ' + k)
    raw, index, truth, _, key = target()
    _, _, panel_rows, _ = panel()
    q = raw.astype(float)
    mask = q.indices < KEYS
    weights = q.data[mask].reshape(-1, 64)
    bank = np.zeros(index.shape[0], dtype=bool)
    bank[panel_rows['docid']] = True
    check(len(truth) == 531 and bank.sum() == 3530 and len(bank) == 297265, 'Data')
    with np.load(root / 'retrieval.npz', allow_pickle=False) as prior:
        groups = prior['group']
        check(len(set(groups)) == 243, 'Groups')
        token = prior['shift_Token']
        forward, _ = ray(weights, token, BOX_MOVE)
        queries = {'Hybrid': q}
        for name, delta in [('Token', token), ('Forward', forward), ('Reverse', -forward)]:
            copy = q.copy()
            copy.data[mask] *= 1. + delta.ravel()
            check((copy.data > 0.).all(), 'Support')
            queries[name] = copy
        changes = evaluate(queries, index, truth, bank, prior)
    draws = np.random.default_rng(SEED).integers(243, size=(4096, 243))
    report = {k: attribute(v, groups, draws) for k, v in changes.items()}
    return dict(parent=RETRIEVAL, index=key, rows=len(truth), groups=len(set(groups)), seed=SEED,
                code=code, bank=int(bank.sum()), report=report, dominant=decision(report), table_sha=HASHES,
                changes_sha={k: fingerprint([v]) for k, v in changes.items()},
                seconds=time.monotonic() - start, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    with Path(__file__).open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        offline()
        print(json.dumps(experiment(), sort_keys=True, allow_nan=False))
