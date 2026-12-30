"""Offline conflict audit using only verified scores. No model loading."""

import argparse
import fcntl
import json
import os
import time
import traceback

import numpy as np

from l1_encode import check, digest
from l2_conflict import evaluate, summarize
import l2_screen as base

PARENT = '2a6d4fc5bad01ae13b0acf622815748713658aaaac3fed0e75f28a8dd2d1e1d7'
ARMS = ('Aligned', 'Prior', 'Shuffle', 'Interaction')


def run(out):
    p = out.parent / 'p2601'
    rc = json.loads((p / 'receipt.json').read_text())
    check(not (p / 'failure.json').exists() and digest(p / 'receipt.json') ==
          json.loads((p / 'done.json').read_text())['receipt'] == PARENT
          and digest(p / 'lock.json') == rc['lock'], 'Parent receipt')
    base.save(out / 'lock.json', dict(parent=PARENT, arms=ARMS))
    parts, stats, counts = {}, {}, {}
    for fold in 'AB':
        path = p / (fold + '-scores.npz')
        check(digest(path) == rc['files'][path.name], 'Changed scores')
        with np.load(path, allow_pickle=False) as f:
            scores = dict(f)
        check(len(scores['sizes']) == 199, 'Roster')
        stats[fold], parts[fold] = {}, {}
        for arm in ARMS:
            count, rows = evaluate(scores, arm)
            counts[fold] = count
            parts[fold][arm] = rows
            stats[fold][arm] = summarize(rows)
    check(sum(counts.values()) == 34828, 'Human pairs')
    stats['pooled'] = {}
    for arm in ARMS:
        a, b = (parts[k][arm] for k in 'AB')
        result = summarize({k: np.r_[v, b[k]] for k, v in a.items()})
        diff = rc['effects']['pooled']['zero']['strict']['mean']
        if arm == 'Aligned':
            check(abs(diff + result['loss']) < 1.e-12, 'Prior result')
        stats['pooled'][arm] = result
    return dict(stats=stats, pairs=counts, parent=PARENT, lock=digest(out / 'lock.json'),
                code={p.name: digest(p) for p in base.CODE.iterdir() if p.is_file()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    name = parser.parse_args().run
    check(name.isalnum() and os.environ.get('CUDA_VISIBLE_DEVICES') == '-1', 'CPU only or invalid run name')
    with (base.ROOT / 'gpu0.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out = base.ROOT / 'results' / name
        out.mkdir()
        start = time.monotonic()
        try:
            record = run(out)
            base.save(out / 'receipt.json', dict(**record, elapsed=time.monotonic() - start))
            base.save(out / 'done.json', dict(receipt=digest(out / 'receipt.json')))
        except BaseException:
            base.save(out / 'failure.json', dict(trace=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()
