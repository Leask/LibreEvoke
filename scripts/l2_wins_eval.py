"""Verify out-of-fold artifacts, then score the two exposed JP FIT pools."""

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
from l2_metrics import describe, evaluate
from l2_probe_run import parent, read
from l2_rank import RADII
from l2_wins import ARMS, FOLDS, judge
from l2_wins_run import data
import l2_screen as base


def validate(folder, rc, rows, labels, sizes):
    key = folder.name
    for name, sha in rc['files'][key].items():
        check(digest(folder / name) == sha, 'Changed artifact: ' + name)
    zero = key.endswith('zero')
    if not zero:
        trace = read(folder / 'trace.json')['rows']
        check(len(trace) == 50 and [v[0] for t in trace for v in t['losses']] == [r[0] for r in rows],
              'Unexpected updates')
        for i, t in enumerate(trace, 1):
            check(t['step'] == i and np.isfinite(t['losses']).all()
                  and np.allclose(t['norms'], np.array(RADII) * i / 50., rtol=0, atol=1.e-7), 'Step')
    with np.load(folder / 'state.npz', allow_pickle=False) as f:
        norm = [np.linalg.norm(f[k].astype(float)) for k in ('wo', 'lift')]
        check(np.allclose(norm, (0., 0.) if zero else RADII, rtol=0, atol=1.e-7), 'Radius')
        ndcg, strict = evaluate(f['fit'], labels, sizes).mean(0).tolist()
        check(rc['fit'][key] == dict(ndcg=ndcg, strict=strict), 'FIT stats')
        return f['held']


def labels(db, rows):
    return (np.concatenate([db['grade'][a:b] for _, a, b in rows]),
            np.array([b - a for _, a, b in rows]))


def run(out):
    path = out.parent / 'w1501'
    sig = digest(path / 'receipt.json')
    rc = read(path / 'receipt.json')
    check(not (path / 'failure.json').exists() and read(path / 'done.json')['receipt'] == sig
          and digest(path / 'lock.json') == rc['lock'], 'Invalid training')
    for k, h in rc['code'].items():
        check(digest(base.CODE / k) == h, 'Code drift: ' + k)
    lock = read(path / 'lock.json')
    db, groups, sha = data()
    check(sha == rc['parent'] == lock['parent'] and list(ARMS) == lock['arms']
          and all(list(map(tuple, lock['groups'][k])) == groups[k] for k in FOLDS), 'Roster')
    c = parent()[1]['calibration']
    extra = c['alpha'] / c['scale']['lexical']
    folds, stats, work, saved = {}, {}, {}, {}
    for key, target in zip(FOLDS, reversed(FOLDS), strict=True):
        train, test = groups[key], groups[target]
        queries = [db['qs'][i] for i, _, _ in test]
        docs = [item for _, a, b in test for item in db['docs'][a:b]]
        y, sizes = labels(db, test)
        saved[key + '_y'], saved[key + '_sizes'] = y, sizes
        lex = lexical(db['docs'], queries, docs)
        lx = (lex[0] @ lex[1].tocsc().T).toarray() * extra
        ref = np.concatenate([db['offset'][a:b] for _, a, b in test])
        check(np.allclose(lx[np.repeat(np.arange(len(test)), sizes), np.arange(len(y))],
                          ref, rtol=1.e-6, atol=1.e-8), 'Lexical drift')
        folds[key], stats[key], work[key] = {}, {}, {}
        for arm in ('zero', *ARMS):
            name = key + arm
            folder = path / name
            gpu = validate(folder, rc, train, *labels(db, train))
            q, d = (sparse.load_npz(folder / (t + '.npz')) for t in ('q', 'd'))
            check(q.shape[1] == d.shape[1] and np.diff(q.indptr).max() <= 64
                  and np.diff(d.indptr).max() <= db['cap'], 'Posting budget')
            local = describe(q, d, sizes)[0].astype(float) / db['scale'] + ref
            check(np.allclose(gpu, local, rtol=1.e-5, atol=2.e-6), 'GPU dot mismatch')
            matrix = (q @ d.tocsc().T).toarray().astype(float) / db['scale'] + lx
            stats[key][arm], folds[key][arm] = score(matrix, local, y, sizes)
            work[key][arm] = account(q, d, lex)
            saved[name], saved[name + '_e'] = local, folds[key][arm][0]
            print('Verified', key, 'to', target, arm)
    with (out / 'scores.npz').open('xb') as stream:
        np.savez(stream, **saved)
    return dict(**judge(folds, work), stats=stats, work=work, parent=sig, fit=rc['fit'],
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
