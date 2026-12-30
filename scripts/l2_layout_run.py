"""Controlled per-list versus 32-list layout checks from two frozen snapshots."""

import argparse
import fcntl
import os
import time
import traceback

import numpy as np

from l1_encode import check, digest
from l2_bank_eval import account, lexical, score
from l2_groups_run import cohort
from l2_layout import changed, summarize
from l2_merge_run import JUDGED, PARENT, source
from l2_metrics import describe
from l2_probe_run import BUDGET, read
from l2_projector_run import original
import l2_screen as base


def run(out):
    db, sha, sizes, keep, _, q0, d0 = source()
    rows, _ = cohort(db, sizes, keep)
    cells, rc, audit = original(rows)
    c = read(BUDGET / 'receipt.json')['markets']['jp']['calibration']
    base.save(out / 'lock.json', dict(parent=PARENT, audit=JUDGED, budget=sha, rows=rows))
    changes, table, stats, work, saved = {}, {}, {}, {}, {}
    for key, other in zip('AB', 'BA', strict=True):
        queries, titles, q, d = cells[other]
        batch_q, batch_d = q0[queries], d0[titles]
        changes[key] = dict(q=changed(q, batch_q), d=changed(d, batch_d))
        n, y = sizes[queries], db['grade'][titles]
        lex = lexical(db['docs'], [db['qs'][i] for i in queries], [db['docs'][j] for j in titles])
        lx = (lex[0] @ lex[1].tocsc().T).toarray() * (c['alpha'] / c['scale']['lexical'])
        stats[key], table[key], work[key] = {}, {}, {}
        for k, x, z in [('zero', q, d), ('q', batch_q, d), ('d', q, batch_d), ('both', batch_q, batch_d)]:
            local = describe(x, z, n)[0].astype(float) / db['scale'] + db['offset'][titles]
            matrix = (x @ z.tocsc().T).toarray().astype(float) / db['scale'] + lx
            stats[key][k], table[key][k] = score(matrix, local, y, n)
            work[key][k] = account(x, z, lex)
            saved[key + k] = np.stack(table[key][k])
            if k == 'zero':
                with np.load(audit, allow_pickle=False) as f:
                    check(np.array_equal(f[key + 'zero'], local)
                          and np.array_equal(f[key + 'zero_e'], table[key][k][0], equal_nan=True)
                          and work[key][k] == rc['work'][key][k], 'Original replay')
    with (out / 'metrics.npz').open('xb') as f:
        np.savez(f, **saved)
    return dict(**summarize(table), rows=changes, stats=stats, work=work, metrics=digest(out / 'metrics.npz'),
                lock=digest(out / 'lock.json'), parent=PARENT, budget=sha, audit=JUDGED,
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
