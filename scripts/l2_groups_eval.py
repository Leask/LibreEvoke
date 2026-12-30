"""Check the fixed grouped training traces and score only the FIT complement."""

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
from l2_groups import ARMS, build, compare, coverage
from l2_groups_run import cohort, training_stats
from l2_rank import RADII
from l2_merge_run import PARENT, source
from l2_metrics import describe
from l2_probe_run import parent, read
import l2_screen as base


def run(out):
    path = out.parent / 'g2101'
    sig = digest(path / 'receipt.json')
    rc = read(path / 'receipt.json')
    check(not (path / 'failure.json').exists() and read(path / 'done.json')['receipt'] == sig
          and digest(path / 'lock.json') == rc['lock'] and PARENT == rc['parent'], 'Code source')
    for k, h in rc['code'].items():
        check(digest(base.CODE / k) == h, 'Mismatch: ' + k)
    db, sha, sizes, keep, doc, q0, d0 = source()
    lock = read(path / 'lock.json')
    check(sha == rc['budget'] == lock['budget'] and np.flatnonzero(keep).tolist() == lock['rows']
          and lock['arms'] == list(ARMS) and lock['radii'] == list(RADII), 'Roster or configuration')
    training, init = cohort(db, sizes, keep)
    labels, lengths = db['grade'][~doc], sizes[~keep]
    check(training == lock['training'] and lock['counts'] == build(db['grade'], training)[2]
          and rc['fit']['zero'] == training_stats(init, labels, lengths), 'Training origin')
    for filename, h in rc['files'].items():
        check(digest(path / filename) == h, 'Changed file: ' + filename)
    for arm in ARMS:
        trace = read(path / (arm + '-trace.json'))['steps']
        check(len(trace) == 100, 'Incomplete training')
        for step, t in enumerate(trace, 1):
            batch = training[4 * (step - 1):4 * step]
            check([row[0] for row in batch] == [v[0] for v in t['losses']]
                  and np.isfinite(t['losses']).all() and t['step'] == step
                  and np.allclose(t['norms'], np.array(RADII) * step / 100., rtol=0, atol=1.e-7), 'Trace')
        with np.load(path / (arm + '-state.npz'), allow_pickle=False) as state:
            norm = [np.linalg.norm(state[k].astype(float)) for k in ('wo', 'lift')]
            check(np.allclose(norm, RADII, rtol=0, atol=1.e-7)
                  and rc['fit'][arm] == training_stats(state['fit'], labels, lengths), 'Endpoint')
    refpool = path.parent / 'vm1701'
    check(digest(refpool / 'receipt.json') == read(refpool / 'done.json')['receipt']
          == 'ee6a9d35159cfbe37ed7eb2f1f52a6971ececa79378b96070ad51932ddce5e77'
          and not (refpool / 'failure.json').exists()
          and digest(refpool / 'scores.npz') == read(refpool / 'receipt.json')['scores'], 'Frozen source')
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

    for name in ('zero', *ARMS):
        q, d = (q0[keep], d0[doc]) if name == 'zero' else (load(name, 'q'), load(name, 'd'))
        check(q.shape[1] == d.shape[1] == q0.shape[1] and np.diff(q.indptr).max() <= 64
              and np.diff(d.indptr).max() <= db['cap'], 'Budget')
        z = describe(q, d, n)[0].astype(float) / db['scale'] + ref
        matrix = (q @ d.tocsc().T).toarray().astype(float) / db['scale'] + lx
        stats[name], rows[name] = score(matrix, z, y, n)
        if name == 'zero':
            with np.load(refpool / 'scores.npz', allow_pickle=False) as old:
                check(np.array_equal(old[name], z) and np.array_equal(old['sizes'], n)
                      and np.array_equal(old['grade'], y)
                      and np.array_equal(old['zero_e'], rows[name][0], equal_nan=True), 'vm1701 mismatch')
        events = coverage(z, y, n)
        rows[name] = (*rows[name], events)
        stats[name]['events'] = float(np.nanmean(events))
        saved[name + '_events'] = events
        del matrix
        work[name] = account(q, d, lex)
        saved[name], saved[name + '_e'] = z, rows[name][0]
        print(name, 'verified')
    valid = [int(np.isfinite(v).sum()) for v in rows['zero']]
    check(valid == [1125, 1138, 783, 783], 'Wrong coverage')
    with (out / 'scores.npz').open('xb') as stream:
        np.savez(stream, **saved)
    return dict(**compare(rows, work), parent=sig, fit=rc['fit'], valid=valid, work=work, stats=stats,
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
