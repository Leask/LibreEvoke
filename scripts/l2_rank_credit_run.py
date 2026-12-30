"""Read-only TRAIN intervention audit and private CPU target cache."""

import fcntl
import json
import os
import socket
import sys
import time

import numpy as np

from l1_encode import check, digest
from l2_fiqa_run import CODE, ROOT, parent, save
from l2_rank_credit import SEED, evidence
from l2_tile_audit import HYBRID, SOURCE, check_sparse, inputs

DATA = '12164e1393e8388ff67f03f1355b62f7c201d9b18d3cd37469e48f847bc429d2'


def labels():
    root, _ = parent('j6401', DATA)
    roles = json.loads((root / 'roles.json').read_text())
    fit = roles['sets']['fit']
    retained = {i: set(keys) for i, keys in roles['keep'].items()}
    groups = {i: {} for i in fit}
    with (root / 'antique-collection.txt').open() as f:
        lookup = {line.split('\t', 1)[0]: i for i, line in enumerate(f)}
    with (root / 'antique-train.qrel').open() as f:
        for line in f:
            i, _, k, grade = line.split()
            if i in groups and k in retained[i]:
                j = lookup[k]
                check(j not in groups[i] and 1 <= int(grade) <= 4, 'Judgment')
                groups[i][j] = int(grade)
    check(len(lookup) == 403666 and len(groups) == len(fit) == 1455, 'Document and question identity')
    check(sum(map(len, groups.values())) == 16263, 'Fit manifest')
    return [sorted(groups[i].items()) for i in fit]


def main():
    name, = sys.argv[1:]
    check(name == CODE.name and name.isalnum() and os.environ['CUDA_VISIBLE_DEVICES'] == '-1', 'CPU only')
    code = {p.name: digest(p) for p in CODE.iterdir() if p.is_file()}
    check(code['l2_tile_audit.py'] == '5f6edddb7722e8ddb9881369063848c92bbafc8969cc0782facd80e10ff8bdc2',
          'Frozen sparse input')
    with (ROOT / 'results/j6403/receipt.json').open('rb') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            with socket.create_connection(('100.116.110.26', 8008), 1.5):
                raise RuntimeError('ClearML reachable: configure first')
        except OSError:
            print('ClearML unavailable; local record', flush=True)
        os.sched_setaffinity(0, {15})
        path = ROOT / 'logs' / name
        start = time.monotonic()
        details = dict(run=name, stage='L2.68a-rank-credit', data=DATA, parent=HYBRID, source=SOURCE, code=code,
                       seed=SEED)
        lock = save(path.with_suffix('.lock'), details)
        q, base = inputs()
        check_sparse(q, base)
        rows = labels()
        payload, stats = evidence(q, base, rows)
        check(stats['summary']['judged'] == 16263 and stats['summary']['audited'] > 0, 'Counterfactual audit')
        dst = path.with_suffix('.npz')
        with dst.open('xb') as handle:
            np.savez(handle, **payload)
        with np.load(dst, allow_pickle=False) as z:
            for k, v in payload.items():
                np.testing.assert_array_equal(z[k], v)
        receipt = dict(**details, lock=lock, payload=digest(dst), seconds=time.monotonic() - start, **stats)
        sha = save(path.with_suffix('.json'), receipt)
        print(stats['summary'], flush=True)
        print('Verified receipt', sha, flush=True)


if __name__ == '__main__':
    main()
