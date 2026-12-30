"""Restore fixed impact heads and score the full background independently."""

import json

import numpy as np
import torch

from l1_encode import check, digest
from l11_metrics import cut
from l2_fiqa_run import parent, run
from l2_impact import ARMS, correction
from l2_impact_fit import SLATES, inputs, predict
from l2_impact_report import NAMES, compare, decide
from l2_impact_slates import cohort, slate
from l2_marginal import metric
from l2_partner import K, ViewHead
from l2_partner_audit import encode
from l2_view_anchor import calibration, cost, visit

TRAIN = '0294189cd56ded3f7a57974a7b8d97b26adb6ccf25e706d578397959a2202a11'


def restore(path, data, q, folds):
    queries = {'Hybrid': cut(q, 64).astype(float)}
    base = data['base'].cpu().numpy()
    keep = data['keep'].cpu().numpy()
    audit = {}
    for arm in ARMS:
        pred = np.full_like(base, np.nan)
        for f in range(5):
            model = ViewHead().to(data['base'].device)
            held = np.flatnonzero(folds == f)
            with np.load(path / f'{arm}-{f}.npz', allow_pickle=False) as z:
                np.testing.assert_array_equal(held, z['held'])
                model.load_state_dict({k: torch.from_numpy(z[k]) for k in model.state_dict()})
                pred[held] = predict(model, data, held)
                np.testing.assert_array_equal(pred[held], z['pred'])
        check(np.isfinite(pred).all() and (pred >= 0.).all(), 'Predicted impacts')
        original = base.astype(float).sum(1)
        np.testing.assert_allclose(pred.astype(float).sum(1), original, atol=0., rtol=2.e-7)
        mass = .5 * np.abs(pred.astype(float) - base).sum(1) / original
        audit[arm] = dict(mean=float(mass.mean()), p95=float(np.percentile(mass, 95)))
        weight = np.zeros((len(folds), 128), dtype=np.float32)
        np.put_along_axis(weight, keep, pred, axis=1)
        queries[arm] = encode(q, weight)
        check((queries[arm].sign() != queries['Hybrid'].sign()).nnz == 0, 'Support')
    return queries, audit


def evaluate(roles, queries, d, lq, ld, slates):
    folds, alpha = slates['folds'], slates['alpha']
    n = len(folds)
    rows = np.arange(n)
    ids = slates['doc'][folds, rows]
    frozen = slates['frozen'][folds, rows]
    tau = slates['tau'][folds, rows, None]
    valid = slates['valid']
    power = np.empty((n, 2))
    dt, lt = d.T.tocsr(), ld.T.tocsr()
    lexical = visit(lq, lt)
    work = {k: visit(x, dt) + lexical for k, x in queries.items()}
    for w in work.values():
        np.testing.assert_array_equal(w, slates['work'])
    costs = {k: cost(v) for k, v in work.items()}
    result = {k: np.empty((n, 2)) for k in NAMES}
    outputs = {k: np.zeros_like(frozen) for k in queries}
    for i in range(0, n, 16):
        sl = slice(i, i + 16)
        words = (lq[sl] @ lt).toarray()
        mixed = words * alpha[folds[sl], None]
        for key, q in queries.items():
            sem = (q[sl] @ dt).toarray()
            live = sem + mixed
            outputs[key][sl] = np.where(valid[sl], np.take_along_axis(live, ids[sl], axis=1), 0.)
            for j, pos in enumerate(roles['gold'][sl]):
                row = i + j
                result[key][row] = metric(live[j], pos)[0, :2]
                if key == 'Hybrid':
                    chosen, temperature = slate(live[j], pos)
                    np.testing.assert_array_equal(chosen, ids[row][valid[row]])
                    np.testing.assert_allclose(temperature, tau[row, 0], atol=1.e-12, rtol=0.)
                    for k, (name, v) in enumerate((('Semantic', sem[j]), ('Lexical', words[j]))):
                        power[row, k] = (np.partition(v, -10)[-10:] ** 2).mean()
                        result[name][row] = metric(v, pos)[0, :2]
        if i + len(words) in (32, 256, 1024, n):
            print('Full readout', i + len(words), flush=True)
    np.testing.assert_allclose(calibration(power, folds, n), alpha, rtol=1.e-12)
    np.testing.assert_array_equal(outputs['Hybrid'], frozen)
    solved = np.where(valid[:, K:], frozen[:, K:], np.inf).min(1) > frozen[:, :K].max(1)
    target = correction(frozen / tau, valid)
    mse = {k: float(np.mean(((((v - frozen) / tau - target) ** 2) * valid).sum(1) / valid.sum(1)))
           for k, v in outputs.items()}
    return result, solved, costs, mse


def experiment(out):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    path, meta = parent('p5402', TRAIN)
    freeze = json.loads((path / 'freeze.json').read_text())
    check(meta['parent'] == freeze['parent'] == SLATES and len(freeze['files']) == 15, 'Model count')
    for k, h in freeze['files'].items():
        check(h == meta['files'][k], 'Weight provenance')
    roles, q, d, lq, ld = cohort()
    data, slates = inputs(roles, q, d)
    queries, mass = restore(path, data, q, slates['folds'])
    del data
    torch.cuda.empty_cache()
    print('Predictions verified', flush=True)
    result, solved, costs, mse = evaluate(roles, queries, d, lq, ld, slates)
    table, delta, strata = compare(roles, result, solved)
    dest = out / 'readout.npz'
    with dest.open('xb') as f:
        np.savez(f, ids=roles['ids'], folds=roles['folds'], groups=roles['groups'], solved=solved, **result)
    summary = dict(n=len(solved), docs=d.shape[0], **decide(table, delta, costs))
    return dict(parent=TRAIN, files={dest.name: digest(dest)}, summary=summary, costs=costs,
                delta=delta, strata=strata, table=table, mass=mass, target_mse=mse)


if __name__ == '__main__':
    run('L2.54d-impact-readout', experiment, gpu=True)
