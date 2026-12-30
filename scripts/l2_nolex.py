"""L2.48: train without lexical scores, at the withdrawn support."""

import json

import numpy as np
import torch

from l1_encode import check, digest
from l2_account_background import TRAINING
from l2_background import csr
from l2_background_data import assemble, grade, matrix
from l2_background_run import BASES, certify, contract, on_device
from l2_channel_account import bootstrap
from l2_fiqa_run import parent, run, save
from l2_keepprice import FIELD
from l2_refresh import fixed_pool, fold_fit
from l2_withdraw import REFRESH, read_folds, visits

ACCOUNT = '5d741b1209b1345dc244bfcfe3c2e9e7b9be847d4f3fba4d3103223dceaa6b1e'
WIDTH = 32768


def suppress(raw, width):
    """Keep the active mask for common fold standardization, not scoring."""
    sem = raw['semantic']
    check(np.array_equal(raw['cols'] < width, sem)
          and (sem.sum(axis=1) > 0).all() and (raw['active'][sem]).all(), 'Semantic keys')
    return dict(raw, cols=np.where(sem, raw['cols'], width),
                base=np.where(sem, raw['base'], 0.),
                order=np.where(sem, raw['order'], 0))


def decision(delta, cost):
    b = delta['B']
    positive = b['ndcg']['ci'][0] > 0. and b['recall']['ci'][0] >= -.002
    negative = b['ndcg']['ci'][1] < 0.
    eligible = cost and all(delta[k]['ndcg']['mean'] >= .005
                            and delta[k]['ndcg']['ci'][0] > 0.
                            and delta[k]['recall']['ci'][0] >= -.002 for k in BASES)
    return dict(drop_for_training=positive, retain_for_training=negative,
                matched_work=cost, replication=eligible)


def reference(root, pins, scores, ids, comp, folds, work):
    _, account = parent('c4701', ACCOUNT)
    check(account['parent'] == REFRESH, 'Account')
    _, model = parent('t4401', TRAINING)
    check(pins == model['pins'] and not pins['passed'], 'No teacher')
    with np.load(root / 'oof.npz', allow_pickle=False) as z:
        for k, v in dict(ids=ids, components=comp, folds=folds, work=work, **scores).items():
            np.testing.assert_array_equal(z[k], v)
        scores['Refresh'] = z['Refresh']
    return account


def compute_b(root, raw, masked, folds, docs, gold, account):
    freeze = json.loads((root / 'freeze.json').read_text())
    check(freeze['parent'] == TRAINING, 'Training chain')
    weights = read_folds(root, freeze['files'], 'Refresh', folds, raw['active'])
    q = matrix(masked['cols'], np.where(raw['semantic'], weights, 0.), docs.shape[1])
    scores = grade(q, docs, gold)
    expected = account['table']['Refresh']['B']
    np.testing.assert_allclose(scores.mean(0), [expected[k] for k in FIELD], rtol=0., atol=1.e-12)
    return q, scores


def train(out, raw, docs, temp, folds):
    dual = [csr(x, 'cuda') for x in (docs, docs.T)]
    data = on_device(raw, 'cuda')
    _, parity = certify(data, docs, dual)
    fixed = fixed_pool(docs, raw, temp.device)
    files, traces = {}, []
    for fold in range(5):
        values, trace = fold_fit(True, fold, folds, data, dual, temp, docs, raw, fixed)
        check(np.array_equal(values['prediction'] > 0, raw['semantic'][values['held']]), 'Support')
        path = out / f'Fresh-{fold}.npz'
        with path.open('xb') as f:
            np.savez(f, **values)
        files[path.name] = digest(path)
        traces.append(trace)
        print('Fresh', fold, trace[-1], flush=True)
    files['freeze.json'] = save(out / 'freeze.json', dict(parent=REFRESH, files=files))
    return files, traces, parity


def experiment(out):
    from l12_witness import idle

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    pins = contract()
    root, r = parent('t4602', REFRESH)
    check(r['parent'] == TRAINING and r['summary']['effect'], 'Dynamic treatment')
    raw, docs, gold, scores, ids, comp, folds, work = assemble(pins['alignment'], None)
    account = reference(root, pins, scores, ids, comp, folds, work)
    masked = suppress(raw, WIDTH)
    d = docs[:, :WIDTH].tocsr()
    check(d.shape == (57600, WIDTH) and np.diff(d.indptr).max() <= 192, 'Document support')
    baseline, scores['B'] = compute_b(root, raw, masked, folds, d, gold, account)
    anchor = matrix(masked['cols'], masked['base'], WIDTH)
    np.testing.assert_array_equal(anchor.indices, baseline.indices)
    np.testing.assert_array_equal(anchor.indptr, baseline.indptr)
    idle()
    # Freeze the same offline loss scale as the hybrid. It is not an inference feature.
    temp, controls = certify(on_device(raw, 'cuda'), docs, [csr(x, 'cuda') for x in (docs, docs.T)])
    np.testing.assert_allclose(controls['temperature'], r['parity']['temperature'], atol=2.e-6, rtol=1.e-4)
    files, traces, parity = train(out, masked, d, temp, folds)
    pred = read_folds(out, files, 'Fresh', folds, raw['semantic'])
    fresh = matrix(masked['cols'], pred, WIDTH)
    np.testing.assert_allclose(fresh.sum(1), anchor.sum(1), rtol=2.e-6, atol=0.)
    postings = d.tocsc()
    cost = visits(fresh, postings)
    for ref in (anchor, baseline):
        np.testing.assert_array_equal(ref.indices, fresh.indices)
        np.testing.assert_array_equal(ref.indptr, fresh.indptr)
        np.testing.assert_array_equal(cost, visits(ref, postings))
    check(np.array_equal([cost.mean(), np.percentile(cost, 95)], account['work']['semantic']), 'Visit totals')
    scores['Fresh'] = grade(fresh, d, gold)
    path = out / 'oof.npz'
    with path.open('xb') as f:
        np.savez(f, ids=ids, components=comp, folds=folds, work=cost, **scores)
    files[path.name] = digest(path)
    table = {k: dict(zip(FIELD, a.mean(0).tolist(), strict=True)) for k, a in scores.items()}
    delta = bootstrap({k: scores['Fresh'] - v for k, v in scores.items() if k != 'Fresh'}, comp)
    summary = dict(queries=len(ids), documents=d.shape[0], visits=float(cost.mean()),
                   p95=float(np.percentile(cost, 95)), peak=torch.cuda.max_memory_allocated(),
                   **decision(delta, True))
    return dict(summary=summary, parent=REFRESH, account=ACCOUNT, files=files, table=table,
                trace=traces, delta=delta, hybrid_control=controls, parity=parity)


if __name__ == '__main__':
    run('L2.48-no-lexical-score', experiment, gpu=True)
