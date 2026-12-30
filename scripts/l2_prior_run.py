"""L2.9a: no optimization, query re-encoding, or unknown labels."""

import argparse
import fcntl
import json
import os
import time
import traceback

import numpy as np

from l1_encode import check, digest
from l2_prior import compare, project
from l2_project_run import inputs, TEACHER
import l2_screen as base


def run(out):
    parent, _, _, _, _, _, _, zero, q, d, t, _, _, y, sizes = inputs()
    check(len(q) == 1536 and len(d) == 25865, 'Panel')
    scores = dict(zero=zero, dense=t, **project(q, d, t, sizes))
    report = compare(scores, y, sizes)
    np.savez(out / 'scores.npz', **scores)
    return dict(**report, parent=parent, teacher=TEACHER, scores=digest(out / 'scores.npz'),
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
