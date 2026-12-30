"""CPU verification of all L2.4b training and scoring contracts."""

import argparse
import fcntl
import json
import os
import time
import traceback

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l2_angle_parent import controls, C_SHA
from l2_factor import turnover
import l2_factor_run as f
from l2_jp_replay import paired, replay
from l2_probe_run import read
from l2_role import ARMS, ROUTING_SEED, signs
from l2_role_run import PREVIOUS, prior, U_SHA
import l2_screen as base


def decision(result, rows):
    stats, work = result['stats'], result['work']
    controls = ('zero', 'C', 'Control')
    gaps = {k: paired(rows, 'Role', k) for k in (*controls, 'dense', 'dense_mix')}
    tests = dict(
        primary=min(gaps[k]['ndcg']['mean'] for k in controls) >= .001,
        lower=gaps['C']['ndcg']['ci'][0] >= -.002,
        retention=min(stats['Role'][m] - stats[k][m] for k in ('zero', 'C')
                      for m in ('strict', 'known_e_100')) >= -.002,
        cost=max(work['Role'][m] / work['zero'][m] for m in ('count', 'mean', 'p95')) <= 1.02)
    return dict(gaps=gaps, checks=tests, eligible=all(tests.values()))


def evaluate(out):
    prior()
    source = digest(out / 'receipt.json')
    check(read(out / 'done.json')['receipt'] == source and not (out / 'failure.json').exists(),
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
          and pre['params'] == 11264 and pre['seed'] == ROUTING_SEED
          and pre['plan'] == digest(out / 'plan.npz'), 'Preflight')
    sizes = base.panel('jp', 2048, lock['config'])[2]
    plan = signs(sizes, lock['training_rows'], f.DEV)
    with np.load(out / 'plan.npz', allow_pickle=False) as p:
        check(np.array_equal(plan[0], p['q']) and np.array_equal(plan[1], p['d']), 'Routes')
    folders, training = {'C': PREVIOUS / 'C'}, {}
    ref = f.original_codes(dict(lengths=sizes, cap=348))
    for name in ARMS:
        path = out / name
        folders[name] = path
        manifest = out / (name + '.json')
        check(digest(manifest) == rc['files'][name], 'Arm hash')
        info = read(manifest)
        check(set(info['files']) == {'weights.npz', 'train.json', 'scores.npz', 'q.npz', 'd.npz'}
              and all(digest(path / k) == h for k, h in info['files'].items()), 'Files')
        trace = read(path / 'train.json')
        losses = np.array(trace['loss'])
        check(trace['first'] != human and losses.shape == (199, 2) and np.isfinite(losses).all()
              and losses[:, 0].tolist() == [v[0] for v in lock['training_rows']], 'Updates')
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
    check(training['Role']['first'] != training['Control']['first'], 'Identical updates')
    result, rows = replay(lock, arrays, folders)
    return dict(**result, **decision(result, rows), training=training, parent=source,
                params=pre['params'], train_seconds=rc['elapsed'], peak_bytes=rc['peak_bytes'],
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
            base.save(out / 'done.json', dict(receipt=sig))
            print(json.dumps(dict(checks=report['checks'], receipt=sig)))
        except BaseException:
            base.save(out / 'failure.json', dict(trace=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()
