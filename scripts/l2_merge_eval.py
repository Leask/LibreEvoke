"""CPU-only, one held pool; no model selection or score averaging."""

import argparse
import fcntl
import json
import os
import time
import traceback

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l2_bank_eval import account, lexical, score
from l2_merge import compare, NAMES
from l2_merge_run import PARENT, source, weights
from l2_metrics import describe
from l2_probe_run import parent, read
import l2_screen as base


def run(out):
    path = out.parent / 'm1701'
    sig = digest(path / 'receipt.json')
    rc = read(path / 'receipt.json')
    check(not (path / 'failure.json').exists() and read(path / 'done.json')['receipt'] == sig
          and digest(path / 'lock.json') == rc['lock'] and PARENT == rc['parent'], 'Code source')
    for k, h in rc['code'].items():
        check(digest(base.CODE / k) == h, 'Mismatch: ' + k)
    db, sha, sizes, keep, doc, q0, d0 = source()
    lock = read(path / 'lock.json')
    check(sha == rc['budget'] == lock['budget'] and np.flatnonzero(keep).tolist() == lock['rows']
          and weights()[1] == rc['geometry'], 'Roster or arithmetic drift')
    y, n = db['grade'][doc], sizes[keep]
    qs = [db['qs'][i] for i in np.flatnonzero(keep)]
    docs = [db['docs'][i] for i in np.flatnonzero(doc)]
    lex = lexical(db['docs'], qs, docs)
    c = parent()[1]['calibration']
    lx = (lex[0] @ lex[1].tocsc().T).toarray() * (c['alpha'] / c['scale']['lexical'])
    ref = db['offset'][doc]
    check(np.allclose(lx[np.repeat(np.arange(len(n)), n), np.arange(len(y))],
                      ref, rtol=1.e-6, atol=1.e-8), 'Lexical replay')
    work, stats, rows, saved = {}, {}, {}, dict(sizes=n, grade=y)

    def load(name, role):
        filename = name + '-' + role + '.npz'
        check(digest(path / filename) == rc['files'][filename], 'Bad code matrix')
        return sparse.load_npz(path / filename)

    for name in ('zero', *NAMES):
        q, d = (q0[keep], d0[doc]) if name == 'zero' else (load(name, 'q'), load(name, 'd'))
        check(q.shape[1] == d.shape[1] == q0.shape[1] and np.diff(q.indptr).max() <= 64
              and np.diff(d.indptr).max() <= db['cap'], 'Budget')
        z = describe(q, d, n)[0].astype(float) / db['scale'] + ref
        matrix = (q @ d.tocsc().T).toarray().astype(float) / db['scale'] + lx
        stats[name], rows[name] = score(matrix, z, y, n)
        del matrix
        work[name] = account(q, d, lex)
        saved[name], saved[name + '_e'] = z, rows[name][0]
        print(name, 'verified')
    valid = [int(np.isfinite(v).sum()) for v in rows['zero']]
    check(valid[1:] == [1138, 783], 'Wrong coverage')
    with (out / 'scores.npz').open('xb') as stream:
        np.savez(stream, **saved)
    return dict(**compare(rows, work), parent=sig, valid=valid, work=work, stats=stats,
                scores=digest(out / 'scores.npz'),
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
