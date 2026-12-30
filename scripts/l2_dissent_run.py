"""L2.29a: train with warnings, score query-only adjustments on another pool."""

import argparse
import fcntl
import os
import time
import traceback

import numpy as np
import torch

from l1_encode import check, digest
from l12_witness import idle
from l2_angle_parent import DENSE
from l2_bank_eval import account, lexical, score
from l2_bank_run import W_SHA
from l2_dissent import (ARMS, KEYS, balanced, basis, context, decide, emit, problem,
                        robust_move, train, turnover)
from l2_exposure_run import dense_input
from l2_merge_run import source
from l2_probe_run import BUDGET, read
from l2_spend import D, Q, features, select
import l2_screen as base

REF = 'c47035152840ba4a00eba89b36647f5039b307f3d03d79dbd7502056dc1ac679'


def compress(q, d):
    df, x = features(q, d)
    u, v = (select(a, df, x, np.zeros(2), share) for a, share in [(q, Q), (d, D)])
    check(np.array_equal(np.diff(v.indptr), np.maximum(1, np.floor(D * np.diff(d.indptr))))
          and np.all(u.sign().astype(float) @ df <= np.floor(Q * (q.sign().astype(float) @ df))), 'Budget')
    attrs = context(d)
    return u, v, basis(u, attrs), attrs


def smoke(q, d, phi, y, n, offset, scale, target, attrs):
    m = int(n[:32].sum())
    loss, counts, info = problem(q[:32], d[:m], phi[:q.indptr[32]], offset[:m],
                                 y[:m], n[:32], scale, target[:m], 'cuda')
    v = info[-1][:128]
    moves = v * torch.linspace(-.4, .4, v.shape[1], device=v.device, dtype=v.dtype)
    options = [moves.sum(1)]
    for j in range(moves.shape[1]):
        options.append(moves[:, :j].sum(1) + moves[:, j + 1:].sum(1))
    check(torch.allclose(robust_move(moves), torch.stack(options).amin(0), atol=1.e-11, rtol=0.), 'Oracle')
    theta = torch.zeros(64, device=v.device, dtype=v.dtype, requires_grad=True)
    risk = loss(theta, 'Guard')
    risk.backward()
    check(torch.isfinite(risk).item() and torch.isfinite(theta.grad).all().item()
          and theta.grad.norm().item() > 0., 'Invalid first gradient')
    trial = np.linspace(-.4, .4, 64)
    joint = emit(q, phi, trial)
    for j in range(32):
        single = emit(q[j], basis(q[j], attrs), trial)
        check((single != joint[j]).nnz == 0, 'Query batch leakage')
    return counts


def local(q, d, n, scale, offset):
    repeated = q[np.repeat(np.arange(len(n)), n)]
    return np.asarray(repeated.multiply(d).sum(axis=1)).ravel().astype(float) / scale + offset


def fit(q, d, y, n, offset, scale, target, out):
    u, v, phi, attrs = compress(q, d)
    prefix = smoke(u, v, phi, y, n, offset, scale, target, attrs)
    loss, info, (i, j, k, flags, sham, _) = problem(u, v, phi, offset, y, n, scale, target, 'cuda')
    check(info['pairs'] == 34828 and min(info['warnings'], info['changed']) >= 256, 'Warning support')
    print('Smoke', prefix, 'full', info, flush=True)
    w = balanced(k, flags, len(n))
    before = local(u, v, n, scale, offset)
    trained, damage = {}, {}
    ledger = dict(i=i, j=j, k=k, warnings=flags, shuffled=sham, Weight=before, target=target)
    for arm in ARMS:
        state = train(loss, arm, 'cuda')
        adjusted = emit(u, phi, state['theta'])
        z = local(adjusted, v, n, scale, offset)
        margin = z[i] - z[j]
        damage[arm] = float(w @ ((margin < 0.) + .5 * (margin == 0.)))
        trained[arm], ledger[arm] = state, z
        print('Trained', arm, state['final'], damage[arm], flush=True)
    with (out / 'train.npz').open('xb') as f:
        np.savez(f, **ledger)
    base.save(out / 'fit.json', trained)
    return {k: v['theta'] for k, v in trained.items()}, damage, info, prefix


def run(out):
    db, sha, sizes, keep, doc, q0, d0 = source()
    old = out.parent / 's2401'
    check(digest(old / 'receipt.json') == read(old / 'done.json')['receipt'] == REF
          and not (old / 'failure.json').exists(), 'Weight baseline')
    rc = read(old / 'receipt.json')
    check(sha == rc['budget'] and digest(old / 'scores.npz') == rc['scores']
          and digest(old / 'lock.json') == rc['lock'], 'Baseline drift')
    check(digest(DENSE / 'receipt.json') == W_SHA, 'Dense reference')
    _, ref, dc = dense_input(sizes)
    del _
    for a in (q0, d0):
        a.sort_indices()
    check((~keep).sum() == 398 and (~doc).sum() == 7055 and doc.sum() == 18810, 'Roster')
    base.save(out / 'lock.json', dict(parent=REF, budget=sha, dense=W_SHA, seed=22901,
                                     queries=np.flatnonzero(~keep).tolist(), arms=ARMS, shares=[Q, D]))
    teacher = ref[~doc].astype(float) / dc['dense'] + db['offset'][~doc]
    params, damage, support, smoke_counts = fit(
        q0[~keep], d0[~doc], db['grade'][~doc], sizes[~keep], db['offset'][~doc],
        db['scale'], teacher, out)
    q, d = q0[keep], d0[doc]
    u, v, phi, attrs = compress(q, d)
    n, y = sizes[keep], db['grade'][doc]
    queries = [db['qs'][i] for i in np.flatnonzero(keep)]
    titles = [db['docs'][i] for i in np.flatnonzero(doc)]
    lex = lexical(db['docs'], queries, titles)
    c = read(BUDGET / 'receipt.json')['markets']['jp']['calibration']
    lx = (lex[0] @ lex[1].tocsc().T).toarray() * (c['alpha'] / c['scale']['lexical'])
    stats, table, work, saved = {}, {}, {}, dict(sizes=n, grade=y)
    baseline = local(u, v, n, db['scale'], db['offset'][doc])
    for arm in ('zero', 'Weight', *ARMS):
        x, z = (q, d) if arm == 'zero' else (u, v)
        if arm in ARMS:
            x = emit(u, phi, params[arm])
            check(np.array_equal(x.indices, u.indices) and np.array_equal(x.indptr, u.indptr), 'Support')
        own = local(x, z, n, db['scale'], db['offset'][doc])
        matrix = (x @ z.tocsc().T).toarray().astype(float) / db['scale'] + lx
        values, results = score(matrix, own, y, n)
        extra = turnover(baseline, own, y, n)
        stats[arm] = dict(**values, rescue=float(np.nanmean(extra[0])), damage=float(np.nanmean(extra[1])))
        table[arm] = dict(zip(KEYS, (*results, *extra), strict=True))
        work[arm] = account(x, z, lex)
        if arm in ('zero', 'Weight'):
            with np.load(old / 'scores.npz', allow_pickle=False) as f:
                check(np.array_equal(f['sizes'], n) and np.array_equal(f['grade'], y)
                      and np.array_equal(f[arm], own) and np.array_equal(f[arm + '_e'], results[0], equal_nan=True)
                      and all(rc['work'][arm][k] == value for k, value in work[arm].items()), 'Replay')
        saved[arm], saved[arm + '_e'] = own, results[0]
        del matrix
        print('Judged', arm, flush=True)
    with (out / 'scores.npz').open('xb') as f:
        np.savez(f, **saved)
    return dict(**decide(table, work, damage), stats=stats, work=work, warnings=damage,
                counts=support, smoke=smoke_counts, parent=REF, budget=sha, dense=W_SHA,
                theta=params, attribute_bytes=int(attrs.nbytes),
                files={f: digest(out / f) for f in ('scores.npz', 'train.npz', 'fit.json')},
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
