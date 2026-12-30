"""Read b2501 weights once; compute full held-pool metrics from stored codes."""

import argparse
import fcntl
import gc
import os
import time
import traceback

import numpy as np
from scipy import sparse
import torch

from l1_encode import check, digest
from l12_witness import idle
from l2_angle_parent import DENSE
from l2_bank import pick, validate
from l2_bank_eval import account, lexical, score
from l2_bank_run import W_SHA
from l2_bridge import anchors, ARMS, margins
from l2_exposure_run import dense_input
from l2_factor_run import pair
from l2_groups_run import cohort
from l2_merge_run import source
from l2_metrics import describe
from l2_probe_run import BUDGET, read, SEED
from l2_rank import attach, RADII
from l2_transfer import compare, decide
import l2_screen as base

PARENT = 'f9457844052ec6ff8212be0abc9771c75c429b61c6b5be46fb4f41c590a63dcd'


def weights(rows, sha):
    path = base.ROOT / 'results/b2501'
    rc = read(path / 'receipt.json')
    lock = read(path / 'lock.json')
    check(not (path / 'failure.json').exists() and digest(path / 'receipt.json') ==
          read(path / 'done.json')['receipt'] == PARENT and digest(path / 'lock.json') == rc['lock']
          and rc['advance'] and rc['budget'] == sha and rows == lock['rows'], 'Parent')
    for k, h in rc['code'].items():
        check(digest(base.CODE / k) == h, 'Code change: ' + k)
    for k, h in rc['files'].items():
        check(digest(path / k) == h, 'Parent file: ' + k)
    states = {}
    for k in ARMS:
        with np.load(path / (k + '-weights.npz'), allow_pickle=False) as f:
            states[k] = [f['arr_' + str(i)] for i in range(len(RADII))]
        check(np.allclose([np.linalg.norm(x.astype(float)) for x in states[k]], RADII), 'Radius')
    return states


@torch.no_grad()
def encode(out, db, states, sizes, keep, doc, q0, d0):
    english, _ = base.english()
    del english
    gc.collect()
    torch.cuda.empty_cache()
    model, tok = base.multilingual()
    torch.manual_seed(SEED)
    blocks = attach(model)
    parts = {k: ([], []) for k in ARMS}
    a = 0
    for i in range(0, len(sizes), 32):
        b = a + int(sizes[i:i + 32].sum())
        cache = {}
        for key in ('zero', *ARMS):
            for j, param in enumerate(blocks.parameters()):
                if key == 'zero':
                    param.zero_()
                else:
                    param.copy_(torch.from_numpy(states[key][j]))
            q, d, _ = pair(model, tok, db, db['qs'][i:i + 32], db['docs'][a:b], cache, key == 'zero', False)
            q, d = (sparse.csr_matrix(x.cpu().numpy()) for x in (q, d))
            if key == 'zero':
                check((q != q0[i:i + 32]).nnz == 0 and (d != d0[a:b]).nnz == 0, 'Frozen drift')
            else:
                parts[key][0].append(q[keep[i:i + 32]])
                parts[key][1].append(d[doc[a:b]])
        a = b
        if i == 0 or (i + 32) % 256 == 0:
            print('Verified through', i + 32, a, flush=True)
    files = {}
    for k, xs in parts.items():
        for role, values in zip(('q', 'd'), xs, strict=True):
            path = out / (k + '-' + role + '.npz')
            sparse.save_npz(path, sparse.vstack(values, format='csr'), compressed=False)
            files[path.name] = digest(path)
    return files


def bank(q, d, titles, queries, lex, n, sizes):
    check(digest(DENSE / 'receipt.json') == W_SHA, 'Teacher')
    (dq, dd), ref, dc = dense_input(sizes)
    dense = (dq[queries] @ dd[titles].T).astype(float)
    sem = (q @ d.tocsc().T).toarray()
    rng = np.random.default_rng(22503)
    rows, ids = [], []
    for i, (length, b) in enumerate(zip(n, n.cumsum(), strict=True)):
        a = b - length
        check(np.allclose(dense[i, a:b], ref[titles[a:b]], rtol=1.e-5, atol=2.e-6), 'Dense replay')
        ids.append(pick(np.stack([lex[i], sem[i], dense[i]]), a, b, rng)[0])
        rows.append((i, a, b))
    ids = np.stack(ids)
    validate(ids, rows, len(titles))
    teacher = dense / dc['dense'] + dc['alpha'] * lex / dc['lexical']
    return ids, teacher


def run(out):
    cfg = base.setup()
    db, sha, sizes, keep, doc, q0, d0 = source()
    rows, _ = cohort(db, sizes, keep)
    states = weights(rows, sha)
    queries, titles = np.flatnonzero(keep), np.flatnonzero(doc)
    n, y = sizes[queries], db['grade'][titles]
    masks = anchors(y, n)
    lex = lexical(db['docs'], [db['qs'][i] for i in queries], [db['docs'][j] for j in titles])
    lx = (lex[0] @ lex[1].tocsc().T).toarray()
    cal = read(BUDGET / 'receipt.json')['markets']['jp']['calibration']
    ids, teacher = bank(q0[keep], d0[doc], titles, queries, lx, n, sizes)
    ix = np.arange(len(n))[:, None], ids
    diag = np.repeat(np.arange(len(n)), n), np.arange(len(y))
    target = teacher[ix]
    goal = margins(teacher[diag], target, masks)
    offset = cal['alpha'] * lx / cal['scale']['lexical']
    check(np.allclose(offset[diag], db['offset'][titles], rtol=1.e-6, atol=1.e-8), 'Lexical replay')
    del teacher, lx
    with (out / 'bank.npz').open('xb') as f:
        np.savez(f, titles=titles, queries=queries, ids=ids, target=target, goal=goal, sizes=n, grade=y)
    base.save(out / 'lock.json', dict(parent=PARENT, budget=sha, config=cfg, mine=22503, arms=ARMS,
                                     bank=digest(out / 'bank.npz'), dense=W_SHA))
    print('Mined', len(n), len(y), flush=True)
    files = encode(out, db, states, sizes, keep, doc, q0, d0)
    saved, work, stats, table = {}, {}, {}, {}
    for k in ('zero', *ARMS):
        if k == 'zero':
            q, d = q0[keep], d0[doc]
        else:
            q, d = (sparse.load_npz(out / (k + '-' + role + '.npz')) for role in ('q', 'd'))
        z, cost = describe(q, d, n)
        check(cost['max_q'] <= 64 and cost['max_d'] <= 348, 'Posting caps')
        local = z.astype(float) / db['scale'] + db['offset'][titles]
        matrix = (q @ d.tocsc().T).toarray().astype(float) / db['scale'] + offset
        stats[k], (e, ndcg, strict) = score(matrix, local, y, n)
        off = matrix[ix]
        error = margins(local, off, masks) - goal
        v = off - target
        within = np.mean((v - v.mean(1, keepdims=True)) ** 2, axis=1)
        table[k] = dict(known=e, ndcg=ndcg, strict=strict, mse=error ** 2,
                        centered=(error - error.mean()) ** 2, within=within)
        stats[k].update(bias=float(error.mean()), **{m: float(table[k][m].mean())
                        for m in ('mse', 'centered', 'within')})
        work[k] = account(q, d, lex)
        saved[k + '_off'], saved[k + '_on'], saved[k + '_e'] = off, local, e
        del matrix
        print('Judged', k, flush=True)
    with (out / 'scores.npz').open('xb') as stream:
        np.savez(stream, **saved)
    files['scores.npz'] = digest(out / 'scores.npz')
    effects = compare(table)
    return dict(**decide(effects, work), effects=effects, files=files, stats=stats, work=work,
                parent=PARENT, budget=sha, dense=W_SHA, known=int(np.isfinite(e).sum()),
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
