"""Offline counterfactuals. Each pair sees a different target, so no nDCG."""

import argparse
import fcntl
import json
import os
import time
import traceback

import numpy as np

from l1_encode import check, digest
from l2_omit import row, summary
from l2_probe_run import read
from l2_project_run import inputs
import l2_screen as base

SOURCE = base.ROOT / 'results/z02'
LOCK = '91ba0684b025e98b3eccacb086eed7c51a24575918808fe94221d64c2632e9b5'


def run(out):
    check(digest(SOURCE / 'receipt.json') == read(SOURCE / 'done.json')['receipt'] == LOCK
          and not (SOURCE / 'failure.json').exists(), 'Bad z02')
    rc = read(SOURCE / 'receipt.json')
    check(digest(SOURCE / 'audit.npz') == rc['audit'] and rc['possible']
          and not rc['eligible'], 'Invalid prerequisite')
    for k, value in rc['code'].items():
        check(digest(base.CODE / k) == value, 'Changed parent ' + k)
    sha, q, d, _, _, scale, _, z, _, _, t, _, _, y, sizes = inputs()
    check(sha == rc['parent'], 'Frozen provenance')
    with np.load(SOURCE / 'audit.npz', allow_pickle=False) as ref:
        w = ref['q_privileged']
        check(np.array_equal(ref['dense'], t) and np.array_equal(ref['zero'], z), 'Reference scores')
    rng = np.random.default_rng(26003)
    rows, counts = [], []
    skipped = short = a = 0
    for i, n in enumerate(sizes):
        b = a + n
        old = q[i:i + 1]
        v = old.data.astype(float)
        x = d[a:b][:, old.indices].toarray().astype(float) * v / scale
        hit = row(x, v, z[a:b], t[a:b], y[a:b], rng, w[i])
        if len(hit):
            rows.append(hit)
            counts.append(len(hit))
            if n < 4:
                short += len(hit)
        else:
            skipped += 1
        a = b
        if (i + 1) % 256 == 0:
            print('lists', i + 1, 'pairs', sum(counts))
    values, lengths = np.vstack(rows), np.array(counts)
    report = summary(values, lengths)
    check(report['rows'] + skipped == len(sizes), 'Roster')
    for k, old_name in [('dense', 'dense'), ('zero', 'zero'), ('all', 'privileged')]:
        check(abs(report['stats'][k] - rc['stats'][old_name]['strict']) < 1.e-12, 'Old estimate ' + k)
    with (out / 'pairs.npz').open('xb') as stream:
        np.savez(stream, values=values, sizes=lengths)
    return dict(**report, short=short, uninformative=skipped,
                parent=LOCK, audit=digest(out / 'pairs.npz'),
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
