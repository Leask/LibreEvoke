"""Read-only train-side mechanism check, after full Band evaluation only."""

import fcntl
import json
import os
from pathlib import Path
import time

import numpy as np

from l1_encode import check, digest
from l2_fiqa_run import CODE, ROOT, parent
from l2_projection_band import ANCHOR, ARMS, EXPAND, FIT, candidates, pick, verified
from l2_projection_band_eval import RETRIEVAL, STAGE
from l2_projection_fit import load
from l2_projection_separate import aggregate, next_step, pairs, summarize, terms
from l2_teacher_panel import offline


def fitted():
    key = json.loads((ROOT / 'results/w8505/done.json').read_text())['receipt']
    _, result = parent('w8505', key)
    check(result['stage'] == STAGE and result['origin'] == RETRIEVAL, 'Evaluation')
    for name, h in result['code'].items():
        check(digest(CODE / name) == h, 'Drift: ' + name)
    folder, fit, pin = verified('w8504', FIT)
    root, teacher, first = verified('w8501', EXPAND)
    check(result['parent'] == pin and fit['parent'] == first and fit['anchor'] == ANCHOR, 'Lineage')
    with np.load(folder / 'matrices.npz', allow_pickle=False) as f:
        model = dict(f)
    return key, result['summary']['advance'], model, fit, root, teacher


def scores(q, h, docs, b, ids, selected, delta):
    batch = []
    for i, take, r in zip(ids, selected, delta, strict=True):
        query = q[i:i + 1].astype(float)
        doc = docs[take]
        local = doc[:, query.indices].toarray() * query.data
        pred = h[i, take] + local @ r
        query.data *= 1. + r
        direct = (query @ doc.T).toarray()[0] + b[i, take]
        np.testing.assert_allclose(pred, direct, atol=1.e-12, rtol=0.)
        batch.append(pred)
    return np.stack(batch)


def experiment():
    check(os.environ['CUDA_VISIBLE_DEVICES'] == '-1', 'CPU')
    start = time.monotonic()
    pin, advance, matrix, fit, folder, teacher = fitted()
    q, rows, _, views, split = load()
    fold = split['fold']
    np.testing.assert_array_equal(fold, matrix['fold'])
    z, h, docs, b, tv, dv = candidates(rows, folder, teacher['summary']['added'], q)
    token, atom = views['Token']
    weights = q.data.reshape(-1, 64).astype(float)
    records, train = [], []
    for k in range(5):
        ids = np.flatnonzero(fold != k)
        selected = pick(z, fold, k)
        target = np.stack([dv[take] @ tv[i] for i, take in zip(ids, selected, strict=True)])
        base = h[ids[:, None], selected]
        initial, accuracy = terms(base, target), pairs(base, target)
        x = dict(Energy=terms(target, target), Frozen=initial, BaseAgreement=accuracy)
        for arm in ARMS:
            w = matrix[arm + '_' + str(k)]
            r = ((token[ids] @ w.T) * atom[ids]).sum(2)
            mass = weights[ids]
            r -= ((r * mass).sum(1) / mass.sum(1))[:, None]
            pred = scores(q, h, docs, b, ids, selected, r)
            x[arm] = terms(pred, target) - initial
            x[arm + 'Agreement'] = pairs(pred, target) - accuracy
        alignment = x['Band'].sum(1).mean()
        check(abs(alignment - fit['fits'][k]['Band']['alignment']) <= 1.e-8, 'Alignment')
        x['paired'] = x['BandAgreement'] - x['WrongBandAgreement']
        train.append(ids)
        records.append(x)
    report = aggregate(train, records)
    route = next_step(advance, report['Band']['mean'], report['paired']['mean'])
    return dict(parent=pin, code={p.name: digest(p) for p in CODE.iterdir() if p.is_file()},
                aggregate=report, folds=[{n: summarize(v) for n, v in d.items()} for d in records],
                rows=len(fold), exposures=sum(map(len, train)), route=route, seconds=time.monotonic() - start)


if __name__ == '__main__':
    with Path(__file__).open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        offline()
        print(json.dumps(experiment(), sort_keys=True, allow_nan=False))
