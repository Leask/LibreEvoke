"""Replay both z02 and f01 without any encoders or new query splits."""

import argparse
import fcntl
import json
import os
import time
import traceback

import numpy as np

from l1_encode import check, digest
from l2_boundaries import audit
from l2_probe_run import parent, read, SOURCE
import l2_screen as base

PANELS = {
    'f01': ('aee5f4b156825ec26b2d97a5afcfc7decefd44b391848402df3294973e445ed0', 'held.npz'),
    'z02': ('91ba0684b025e98b3eccacb086eed7c51a24575918808fe94221d64c2632e9b5', 'audit.npz'),
}


def run(out):
    frozen = parent()[0]
    with np.load(SOURCE / 'jp.npz', allow_pickle=False) as ref:
        lengths = ref['length'][:1536]
        grades = ref['grade'][:int(sum(lengths))]
    result = {}
    for name, (sha, file) in PANELS.items():
        root = base.ROOT / 'results' / name
        check(not (root / 'failure.json').exists()
              and read(root / 'done.json')['receipt'] == digest(root / 'receipt.json') == sha,
              'Unverified panel')
        rc = read(root / 'receipt.json')
        check(rc.get('frozen', rc['parent']) == frozen and digest(root / file) == rc['audit'],
              'Panel hash')
        with np.load(root / file, allow_pickle=False) as src:
            n = 2 if name == 'f01' else 1
            ids = np.arange(len(grades))
            sizes = lengths
            if n == 2:
                offsets = np.r_[0, lengths.cumsum()]
                ids = np.concatenate([np.arange(a + j, b, 2)
                                      for a, b in zip(offsets[:-1], offsets[1:], strict=True)
                                      for j in (0, 1)])
                sizes = np.column_stack([(lengths + 1) // 2, lengths // 2]).ravel()
                check(np.array_equal(src['order'], ids) and np.array_equal(src['sizes'], sizes),
                      'Half layout')
            data = {k: src[k] for k in rc['stats']}
        result[name] = audit(data, grades[ids], sizes, n, rc['stats'])
    return dict(panels=result, sources=PANELS, checks=dict(replayed=True),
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
