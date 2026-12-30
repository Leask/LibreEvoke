"""Known-query proxy-family isolation with an existing odd/even split."""

import argparse
import fcntl
import json
import os
import time
import traceback

import numpy as np

from l1_encode import check, digest
from l2_halves import fit, report
from l2_metrics import describe
from l2_probe_run import read, BUDGET
from l2_project_run import inputs
import l2_screen as base

SOURCE = base.ROOT / 'results/o01'
LOCK = '167d9e55393e9da014925ead077e6d33aa4abf0bc3d0879e9996f244f5ecccfe'


def run(out):
    check(digest(SOURCE / 'receipt.json') == read(SOURCE / 'done.json')['receipt'] == LOCK
          and not (SOURCE / 'failure.json').exists(), 'Bad o01')
    rc = read(SOURCE / 'receipt.json')
    check(rc['eligible'] and digest(SOURCE / 'pairs.npz') == rc['audit'], 'Prerequisite')
    for k, value in rc['code'].items():
        check(digest(base.CODE / k) == value, 'Changed code ' + k)
    sha, q, d, _, _, scale, _, z, _, _, t, _, sem, y, sizes = inputs()
    path = base.ROSTER / 'data/jp.json'
    check(digest(path) == read(BUDGET / 'lock.json')['config']['rows']['jp'], 'Roster')
    rows = read(path)['rows'][:len(sizes)]
    products, groups = zip(*[pair for _, _, entries in rows for pair in entries], strict=True)
    check(len(set(groups)) == len(set(products)) == len(y)
          and np.array_equal([len(r[2]) for r in rows], sizes), 'Family reuse')
    rng = np.random.default_rng(26004)
    order, lengths, real, shuffled = [], [], [], []
    a = 0
    for i, n in enumerate(sizes):
        b = a + n
        v = q[i:i + 1]
        orig = v.data.astype(float)
        x = d[a:b][:, v.indices].toarray().astype(float) * orig / scale
        for side in range(2):
            test, w, control = fit(x, orig, z[a:b], t[a:b], side, rng)
            check(not set(groups[a + side:b:2]).intersection(groups[a + 1 - side:b:2]), 'Leak')
            order.extend(a + test)
            lengths.append(len(test))
            real.append(w)
            shuffled.append(control)
        a = b
    ix, sz = np.asarray(order), np.asarray(lengths)
    check(np.array_equal(np.sort(ix), np.arange(len(y))), 'Missing titles')
    predictions = dict(zero=z[ix], dense=t[ix])
    query = q[np.repeat(np.arange(len(sizes)), 2)]
    docs = d[ix]
    baseline, _ = describe(query, docs, sz)
    check(np.array_equal(baseline, sem[ix]), 'Mixed mapping')
    for k, values in [('other', real), ('shuffled', shuffled)]:
        model = query.copy()
        model.data[:] = np.asarray(values).ravel()
        check((model.data > 0).all(), 'Support')
        raw, _ = describe(model, docs, sz)
        predictions[k] = z[ix] + (raw.astype(float) - sem[ix].astype(float)) / scale
    result = report(predictions, y[ix], sz)
    with (out / 'held.npz').open('xb') as stream:
        np.savez(stream, order=ix, sizes=sz, q_real=np.asarray(real, dtype=np.float16),
                 q_control=np.asarray(shuffled, dtype=np.float16), **predictions)
    return dict(**result, parent=LOCK, frozen=sha, audit=digest(out / 'held.npz'),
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
            base.save(out / 'done.json', dict(receipt=sig))
            print(json.dumps(dict(checks=report['checks'], receipt=sig)))
        except BaseException:
            base.save(out / 'failure.json', dict(trace=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()
