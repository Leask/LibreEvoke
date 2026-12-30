"""Build a single immutable CPU-only JP FIT competition bank."""

import argparse
import fcntl
import os
import time
import traceback

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l11_metrics import cut
from l2_angle_parent import CONTROL, C_SHA, DENSE
from l2_bank import pick, residuals, shuffle_indices, validate
from l2_exposure import bm25
from l2_exposure_run import dense_input
from l2_local_run import EXPECTED, FIT, inputs
from l2_probe_run import BUDGET, read
import l2_screen as base

W_SHA = '346d92fbb95810acbe66ea9f766295d70cec7bc855f40d6361a9c319143ddcec'


def training_rows(sizes, grade):
    check(digest(CONTROL / 'receipt.json') == C_SHA
          and digest(CONTROL / 'lock.json') == read(CONTROL / 'receipt.json')['lock'],
          'Missing training order')
    rows = read(CONTROL / 'lock.json')['training_rows']
    ends = sizes.cumsum()
    expected = [[i, int(b - n), int(b)] for i, (b, n) in enumerate(zip(ends, sizes))
                if i < 256 and np.ptp(grade[b - n:b])]
    check(len(expected) == 199 and rows == expected, 'JP query rows')
    return rows


def mine(out):
    _, controls, grade, sizes = inputs()
    cfg = read(BUDGET / 'lock.json')['config']
    check(digest(DENSE / 'receipt.json') == W_SHA, 'Wrong dense')
    check(all(digest(base.raw(k)) == sha for k, sha in cfg['source'].items()), 'Changed source')
    qs, docs, n, y = base.panel('jp', FIT, cfg)
    check(np.array_equal(sizes, n) and np.array_equal(grade, y)
          and len(docs) == 25865, 'Missing panel')
    rows = training_rows(sizes, grade)
    lq, ld = bm25(qs, docs)
    sq = sparse.load_npz(BUDGET / 'jp-multi-q.npz')[:FIT]
    sd = cut(sparse.load_npz(BUDGET / 'jp-multi-d.npz')[:len(docs)], 348)
    (dq, dd), ref, dc = dense_input(sizes)
    cal = read(BUDGET / 'receipt.json')['markets']['jp']['calibration']
    base.save(out / 'lock.json', dict(
        code={p.name: digest(p) for p in base.CODE.iterdir() if p.is_file()},
        budget=EXPECTED, control=C_SHA, dense=W_SHA, rows=rows, mining=24001, permutation=24002))
    ids, banks, ties, zeros = [], [], [], []
    rng = np.random.default_rng(24001)
    lt, st = ld.tocsc().T, sd.tocsc().T
    for start in range(0, len(rows), 16):
        group = rows[start:start + 16]
        index = np.array([i for i, _, _ in group])
        raw = [(lq[index] @ lt).toarray(), (sq[index] @ st).toarray(), dq[index] @ dd.T]
        for j, (i, a, b) in enumerate(group):
            scores = np.array([x[j] for x in raw], dtype=float)
            for z, v, tol in zip(scores, [controls['lexical'], controls['matched'], ref],
                                 [1.e-10, 2.e-6, 2.e-6], strict=True):
                check(np.allclose(z[a:b], v[a:b], rtol=1.e-5 if tol > 1.e-10 else 0., atol=tol),
                      'Reconstruction')
            chosen, tie, zero = pick(scores, a, b, rng)
            ids.append(chosen)
            banks.append(scores[:, chosen])
            ties.append(tie)
            zeros.append(zero)
    ids = np.stack(ids)
    validate(ids, rows, len(docs))
    lexical, sparse_dot, dense = np.stack(banks).transpose(1, 0, 2)
    teacher = dense / dc['dense'] + dc['alpha'] * lexical / dc['lexical']
    offset = cal['alpha'] * lexical / cal['scale']['lexical']
    frozen = sparse_dot / cal['scale']['matched'] + offset
    perm = shuffle_indices(len(rows))
    _, _, screen = residuals(teacher, frozen, perm)
    file = out / 'bank.npz'
    with file.open('xb') as f:
        np.savez(f, ids=ids, target=teacher, offset=offset, permutation=perm, reference=frozen)
    return dict(bank=digest(file), screen=screen, unique=int(np.unique(ids).size),
                ties=np.sum(ties, axis=0).tolist(), zeros=np.sum(zeros, axis=0).tolist(),
                eligible=screen['support'] >= 128 and screen['changed'] >= 128)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    name = parser.parse_args().run
    check(name.isalnum() and os.environ.get('CUDA_VISIBLE_DEVICES') == '-1', 'CPU only')
    with (base.ROOT / 'gpu0.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out = base.ROOT / 'results' / name
        out.mkdir()
        start = time.monotonic()
        try:
            base.save(out / 'receipt.json', dict(**mine(out), lock=digest(out / 'lock.json'),
                                                  elapsed=time.monotonic() - start))
            base.save(out / 'done.json', dict(receipt=digest(out / 'receipt.json')))
        except BaseException:
            base.save(out / 'failure.json', dict(trace=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()
