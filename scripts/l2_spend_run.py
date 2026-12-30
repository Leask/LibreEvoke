"""Train and measure a two-sided selection head on historical JP FIT."""

import argparse
import fcntl
import os
import time
import traceback

import numpy as np
import torch

from l1_encode import check, digest
from l12_witness import idle
from l2_bank_eval import account, lexical, score
from l2_exposure import distribution
from l2_merge_run import source
from l2_probe_run import parent, read
import l2_screen as base
from l2_spend import ARMS, D, Q, decide, features, problem, select, train

REF = 'dfa2d81b2a7d1ba3ef2a8503bdf196333560466d5a833d130e646e508c91f5ac'


def run(out):
    db, sha, sizes, keep, doc, q0, d0 = source()
    old = base.ROOT / 'results/vg2101'
    check(not (old / 'failure.json').exists() and digest(old / 'receipt.json') ==
          read(old / 'done.json')['receipt'] == REF, 'Reference')
    rc = read(old / 'receipt.json')
    check(digest(old / 'scores.npz') == rc['scores'], 'Scoring anchor')
    for x in (q0, d0):
        x.sort_indices()
        check(x.has_canonical_format, 'Malformed codes')
    labels = db['grade']
    torch.manual_seed(22401)
    loss, edges = problem(q0[~keep], d0[~doc], labels[~doc], sizes[~keep],
                          db['offset'][~doc], db['scale'], 'cuda')
    check(edges == 34828 and (~keep).sum() == 398 and (~doc).sum() == 7055, 'JP A+B')
    base.save(out / 'lock.json', dict(budget=sha, reference=REF, train=np.flatnonzero(~keep).tolist(),
                                      edges=edges, seed=22401, arms=ARMS, shares=[Q, D]))
    fitted = {}
    for k in ARMS:
        fitted[k] = train(loss, k, 'cuda')
        print('Trained', k, fitted[k]['trace'][-1], flush=True)
    del loss
    base.save(out / 'fit.json', fitted)
    q, d = q0[keep], d0[doc]
    df, x = features(q, d)
    y, n = labels[doc], sizes[keep]
    qs = [db['qs'][i] for i in np.flatnonzero(keep)]
    docs = [db['docs'][i] for i in np.flatnonzero(doc)]
    lex = lexical(db['docs'], qs, docs)
    c = parent()[1]['calibration']
    lx = (lex[0] @ lex[1].tocsc().T).toarray() * (c['alpha'] / c['scale']['lexical'])
    offset = db['offset'][doc]
    stats, rows, work = {}, {}, {}
    saved = dict(sizes=n, grade=y)
    both = None
    for arm in ('zero', *ARMS, 'Weight'):
        u, v = q, d
        if arm != 'zero':
            theta = fitted[arm]['theta'] if arm in fitted else np.zeros((2, 2))
            u, v = select(q, df, x, theta[0], Q), select(d, df, x, theta[1], D)
            use = np.asarray(u.sign().astype(float) @ df)
            budget = np.asarray(q.sign().astype(float) @ df)
            check((use <= np.floor(Q * budget)).all(), 'Spend overrun')
            check(np.array_equal(np.diff(v.indptr), np.maximum(1, np.floor(D * np.diff(d.indptr)))), 'Storage')
            if arm == 'Joint':
                both = u, v
        repeated = u[np.repeat(np.arange(len(n)), n)]
        dot = np.asarray(repeated.multiply(v).sum(axis=1)).ravel()
        local = dot.astype(float) / db['scale'] + offset
        matrix = (u @ v.tocsc().T).toarray().astype(float) / db['scale'] + lx
        stats[arm], obs = score(matrix, local, y, n)
        if arm == 'zero':
            with np.load(old / 'scores.npz', allow_pickle=False) as f:
                check(np.array_equal(f['sizes'], n) and np.array_equal(f['grade'], y)
                      and np.array_equal(f['zero'], local) and
                      np.array_equal(f['zero_e'], obs[0], equal_nan=True), 'Frozen drift')
        rows[arm] = dict(zip(('known_e_100', 'ndcg', 'strict'), obs, strict=True))
        touched = (matrix > 0).sum(1)
        work[arm] = dict(**account(u, v, lex), touched=distribution(touched), nq=int(u.nnz), nd=int(v.nnz),
                         empty=int((np.diff(u.indptr) == 0).sum()))
        if both is not None:
            work[arm]['changed_vs_joint'] = [int(((left != right).getnnz(axis=1) > 0).sum())
                                             for left, right in zip((u, v), both, strict=True)]
        del matrix
        saved[arm], saved[arm + '_e'], saved[arm + '_hits'] = local, obs[0], touched
        print('Evaluated', arm, flush=True)
    path = out / 'scores.npz'
    with path.open('xb') as stream:
        np.savez(stream, **saved)
    return dict(**decide(rows, work), fitted=fitted, reference=REF, budget=sha, stats=stats, work=work,
                scores=digest(path), fit_sha=digest(out / 'fit.json'),
                code={p.name: digest(p) for p in base.CODE.iterdir() if p.is_file()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    name = parser.parse_args().run
    check(name.isalnum() and os.environ.get('CUDA_VISIBLE_DEVICES') == '0', 'GPU or name')
    with (base.ROOT / 'gpu0.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        idle()
        out = base.ROOT / 'results' / name
        out.mkdir()
        start = time.monotonic()
        try:
            torch.set_num_threads(1)
            torch.use_deterministic_algorithms(True)
            torch.backends.cuda.matmul.allow_tf32 = False
            record = run(out)
            base.save(out / 'receipt.json', dict(
                **record, lock=digest(out / 'lock.json'), elapsed=time.monotonic() - start,
                peak_bytes=torch.cuda.max_memory_allocated()))
            base.save(out / 'done.json', dict(receipt=digest(out / 'receipt.json')))
        except BaseException:
            base.save(out / 'failure.json', dict(trace=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()
