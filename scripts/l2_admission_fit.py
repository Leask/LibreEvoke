"""L2.68b: fit on the CPU using immutable ANTIQUE FIT credits only."""

import json
import os
import resource
import socket

import numpy as np

from l1_encode import check, digest
from l2_admission import Catalog, SEED, learn
from l2_fiqa_run import ROOT, run
from l2_tile_audit import HYBRID, SOURCE, check_sparse, inputs

CREDIT = 'd25b27762a582401781f16ac721a995a93fa0ee087472f547b1d485980a47ab6'


def offline():
    try:
        with socket.create_connection(('100.116.110.26', 8008), 1.5):
            raise RuntimeError('ClearML available; configure first')
    except OSError:
        print('ClearML unavailable; local receipts', flush=True)
    os.sched_setaffinity(0, {15})


def fit(out):
    log = ROOT / 'logs/k6801'
    record = log.with_suffix('.json')
    check(digest(record) == CREDIT, 'Credit receipt')
    r = json.loads(record.read_text())
    check(r['lock'] == digest(log.with_suffix('.lock')) and r['summary']['ready'], 'Evidence')
    check(r['parent'] == HYBRID and r['source'] == SOURCE and r['payload'] == digest(log.with_suffix('.npz')),
          'Credit lineage')
    for name in ('l2_tile_audit.py', 'l2_rank_credit.py', 'l2_fiqa.py', 'l2_fiqa_run.py'):
        check(digest(ROOT / 'code' / out.name / name) == r['code'][name], 'Frozen code')
    with np.load(log.with_suffix('.npz'), allow_pickle=False) as z:
        data = dict(z)
    query, base = inputs()
    check_sparse(query, base)
    sem = base[:, :32768].tocsr()
    words = np.bincount(base.indices[sem.nnz:], minlength=sem.shape[0])
    del base, query
    bank = Catalog(sem, words)
    check(int(bank.active.sum()) == r['summary']['contestable_keys']
          and int(bank.cap.sum()) == r['summary']['semantic']
          and int(bank.protect.sum()) == r['summary']['protected'], 'Reconstructed quotas')
    print('Verified training pool', len(bank.pool), flush=True)
    model, summary = learn(bank, data)
    p = out / 'weights.npz'
    with p.open('xb') as f:
        np.savez(f, **model)
    with np.load(p, allow_pickle=False) as z:
        for name, v in model.items():
            np.testing.assert_array_equal(z[name], v)
    return dict(parent=CREDIT, source=SOURCE, hybrid=HYBRID, learner_seed=SEED, eligible=len(bank.pool),
                summary=summary, weights={name: w.tolist() for name, w in model.items()},
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, files={p.name: digest(p)})


if __name__ == '__main__':
    offline()
    run('L2.68b-learn', fit)
