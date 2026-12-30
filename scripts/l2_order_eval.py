"""CPU verification of all L2.9b training and scoring contracts."""

import argparse
import fcntl
import json
import os
import time
import traceback

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l2_angle_parent import controls, C_SHA, DENSE
from l2_factor import turnover
import l2_factor_run as f
from l2_jp_replay import paired, replay
from l2_probe_run import read, SEED
from l2_assignment_fit import artifacts
from l2_order import ARMS, error
from l2_order_run import SOURCE, source
from l2_fit import panel
from l2_boundaries import audit
from l2_role_run import PREVIOUS, prior, U_SHA
import l2_screen as base


def decision(result, rows, fit):
    stats, work = result['stats'], result['work']
    controls = ('zero', 'C', 'Permute', 'Grade')
    gaps = {k: paired(rows, 'Order', k) for k in (*controls, 'dense', 'dense_mix')}
    tests = dict(
        transfer_fit=all(fit['Order']['error'] < fit[k]['error'] for k in controls),
        primary=min(gaps[k]['ndcg']['mean'] for k in controls) >= .001,
        lower=gaps['C']['ndcg']['ci'][0] >= -.002,
        retention=min(stats['Order'][m] - stats[k][m] for k in ('zero', 'C')
                      for m in ('strict', 'known_e_100')) >= -.002,
        cost=max(work['Order'][m] / work['zero'][m] for m in ('count', 'mean', 'p95')) <= 1.02)
    return dict(gaps=gaps, checks=tests, eligible=all(tests.values()))


def evaluate(out):
    prior()
    train_sha = digest(out / 'receipt.json')
    check(read(out / 'done.json')['receipt'] == train_sha and not (out / 'failure.json').exists(),
          'Missing training receipt')
    rc = read(out / 'receipt.json')
    check(rc['lock'] == digest(out / 'lock.json') and rc['checks'] == digest(out / 'preflight.json')
          and set(rc['files']) == set(ARMS), 'Manifest')
    lock, pre = read(out / 'lock.json'), read(out / 'preflight.json')
    for k, h in lock['config']['code'].items():
        if k.startswith(('l2', 'test_l2')):
            check(digest(base.CODE / k) == h, 'Different code: ' + k)
    arrays, human = controls(lock)
    check(pre['control'] == C_SHA and pre['previous'] == U_SHA and pre['shared'] == human
          and pre['params'] == 11264 and pre['seed'] == SEED, 'Preflight')
    _, _, sizes, y = base.panel('jp', 2048, lock['config'])
    _, _, train_scores = artifacts()
    goals, support = source(lock['training_rows'], y)
    check(pre['teacher'] == SOURCE and pre['support'] == support, 'Supervision drift')
    folders, training = {'C': PREVIOUS / 'C'}, {}
    ref = f.original_codes(dict(lengths=sizes, cap=348))
    for name in ARMS:
        path = out / name
        folders[name] = path
        manifest = out / (name + '.json')
        check(digest(manifest) == rc['files'][name], 'Arm hash')
        info = read(manifest)
        check(set(info['files']) == {'weights.npz', 'train.json', 'scores.npz', 'q.npz', 'd.npz', 'fit.npy'}
              and all(digest(path / k) == h for k, h in info['files'].items()), 'Files')
        trace = read(path / 'train.json')
        losses = np.array(trace['loss'])
        check(len(trace['first']) == 64 and losses.shape == (199, 2) and np.isfinite(losses).all()
              and losses[:, 0].tolist() == [v[0] for v in lock['training_rows']], 'Updates')
        train_scores[name] = np.load(path / 'fit.npy', allow_pickle=False)
        with np.load(path / 'weights.npz', allow_pickle=False) as w:
            check(sum(v.size for v in w.values()) == 11264
                  and all(np.isfinite(v).all() for v in w.values()), 'Parameters')
        with np.load(path / 'scores.npz', allow_pickle=False) as a:
            arrays[name] = dict(a)
        for key, zero in zip(('q', 'd'), ref, strict=True):
            data = sparse.load_npz(path / (key + '.npz'))
            drift = turnover(zero, data, False)
            for k, v in drift.items():
                check(np.isclose(info[key][k], v, rtol=1.e-6 if k == 'relative_norm' else 0., atol=0.),
                      'Posting drift')
        training[name] = dict(loss=float(losses[:, 1].mean()), first=trace['first'],
                              q=info['q'], d=info['d'])
    lengths = np.array([len(t) for t in goals['Order']])
    grades = np.concatenate([y[a:b] for _, a, b in lock['training_rows']])
    fit = {}
    for k, z in train_scores.items():
        values = np.split(z, lengths.cumsum()[:-1])
        observed = error(values, goals['Order'])
        check(np.isfinite(observed), 'Invalid endpoint')
        fit[k] = dict(error=observed, **panel(train_scores['zero'], z, grades, lengths))
    result, rows = replay(lock, arrays, folders)
    start = int(sizes[:f.DEV].sum())
    scores = {arm: data['mixed'] for arm, data in arrays.items()}
    with np.load(DENSE / 'scores.npz', allow_pickle=False) as data:
        scores['dense'] = data['dense'][start:]
    prefix = audit(scores, y[start:], sizes[f.DEV:], 1, {k: result['stats'][k] for k in scores})
    return dict(**result, **decision(result, rows, fit), training=training, parent=train_sha, prefix=prefix,
                support=support, fit=fit, params=pre['params'],
                train_seconds=rc['elapsed'], peak_bytes=rc['peak_bytes'],
                code={p.name: digest(p) for p in base.CODE.iterdir() if p.is_file()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    parser.add_argument('evaluation')
    args = parser.parse_args()
    check(args.run.isalnum() and args.evaluation.isalnum()
          and os.environ.get('CUDA_VISIBLE_DEVICES') == '-1', 'CPU only')
    with (base.ROOT / 'gpu0.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out = base.ROOT / 'results' / args.evaluation
        out.mkdir()
        start = time.monotonic()
        try:
            report = evaluate(out.parent / args.run)
            base.save(out / 'receipt.json', dict(**report, elapsed=time.monotonic() - start))
            sig = digest(out / 'receipt.json')
            print(json.dumps(dict(checks=report['checks'], receipt=sig)), flush=True)
            base.save(out / 'done.json', dict(receipt=sig))
        except BaseException:
            base.save(out / 'failure.json', dict(trace=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()
