"""Matched A/B comparison with complete prior baseline replay."""

import argparse
import fcntl
import json
import os
import time
import traceback

import numpy as np

from l1_encode import check, digest
from l2_angle_parent import C_SHA, controls
from l2_breadth import ARMS, cohorts, decide
from l2_breadth_run import TRANSFER, trigger
from l2_jp_replay import paired, replay
from l2_probe_run import read
import l2_screen as base


def run(out):
    trigger()
    path = out.parent / 'b1201'
    rc = read(path / 'receipt.json')
    sig = digest(path / 'receipt.json')
    check(not (path / 'failure.json').exists()
          and read(path / 'done.json')['receipt'] == sig and rc['transfer'] == TRANSFER
          and rc['control'] == C_SHA and rc['lock'] == digest(path / 'lock.json'), 'Parent')
    for k, h in rc['code'].items():
        check(digest(base.CODE / k) == h, k)
    for k, h in rc['files'].items():
        check(digest(path / k) == h, k)
    lock = read(path / 'lock.json')
    schema = path / 'control/lock.json'
    check(digest(schema) == lock['protocol'] and tuple(lock['arms']) == ARMS, 'Design')
    prior = read(schema)
    scores, expected = controls(prior)
    check(expected == rc['first'], 'C mismatch')
    _, _, sizes, y = base.panel('jp', 1536, prior['config'])
    groups = cohorts(y, sizes, prior['training_rows'])
    check(all(list(map(tuple, lock['rows'][k])) == v for k, v in groups.items()), 'Input order')
    folders = {}
    for arm in ('C', *ARMS):
        folder = path / arm
        files = read(path / (arm + '.json'))['files']
        need = {'q.npz', 'd.npz'}
        if arm != 'C':
            need |= {'weights.npz', 'scores.npz', 'train.json'}
        check(set(files) == need and all(digest(folder / k) == h for k, h in files.items()), arm)
        folders[arm] = folder
        if arm != 'C':
            with np.load(folder / 'scores.npz', allow_pickle=False) as data:
                scores[arm] = dict(data)
    for arm in ('B', *ARMS):
        folder = path / arm
        log = read(folder / 'train.json')
        check([v[0] for v in log['loss']] == [v[0] for v in groups[arm[-1]]]
              and np.isfinite(log['loss']).all() and len(log['first']) == 64, 'Trace')
        with np.load(folder / 'weights.npz', allow_pickle=False) as data:
            check(sum(v.size for v in data.values()) == 11264
                  and all(np.isfinite(v).all() for v in data.values()), 'Weights')
    stats, rows = replay(prior, scores, folders)
    gaps = {arm: {k: paired(rows, arm, k) for k in ('zero', 'C', 'dense')} for arm in ARMS}
    with (out / 'metrics.npz').open('xb') as stream:
        np.savez(stream, **{k: np.stack(v) for k, v in rows.items()})
    return dict(**stats, **decide(stats['stats'], stats['work'], rows), gaps=gaps, parent=sig,
                metrics=digest(out / 'metrics.npz'),
                code={p.name: digest(p) for p in base.CODE.iterdir() if p.is_file()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('evaluation')
    args = parser.parse_args()
    check(args.evaluation.isalnum()
          and os.environ.get('CUDA_VISIBLE_DEVICES') == '-1', 'CPU only')
    with (base.ROOT / 'gpu0.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out = base.ROOT / 'results' / args.evaluation
        out.mkdir()
        start = time.monotonic()
        try:
            report = run(out)
            base.save(out / 'receipt.json', dict(**report, elapsed=time.monotonic() - start))
            sig = digest(out / 'receipt.json')
            print(json.dumps(dict(checks=report['checks'], receipt=sig)), flush=True)
            base.save(out / 'done.json', dict(receipt=sig))
        except BaseException:
            base.save(out / 'failure.json', dict(trace=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()
