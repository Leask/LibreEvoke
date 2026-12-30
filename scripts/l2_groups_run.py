"""Train mSlideOn on the graded-event bank and encode the fixed remainder."""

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
from l2_angle_run import score
from l2_factor_run import pair
from l2_groups import ARMS, build, coverage, objective
from l2_merge_run import PARENT, source
from l2_metrics import evaluate
from l2_probe_run import read, SEED
from l2_rank import attach, project, RADII
import l2_screen as base


def cohort(db, sizes, keep):
    p = base.ROOT / 'results/w1501'
    rc = read(p / 'receipt.json')
    check(digest(p / 'receipt.json') == read(p / 'done.json')['receipt'] == PARENT
          and digest(p / 'lock.json') == rc['lock'] and not (p / 'failure.json').exists(), 'Parent')
    groups = read(p / 'lock.json')['groups']
    rows, origin = [], []
    for k in ('A', 'B'):
        rows.extend(groups[k])
        path = p / (k + 'zero') / 'state.npz'
        check(digest(path) == rc['files'][k + 'zero'][path.name], 'Training origin')
        with np.load(path, allow_pickle=False) as f:
            origin.append(f['fit'])
    expected = [[i, int(b - n), int(b)] for i, (b, n) in enumerate(zip(sizes.cumsum(), sizes)) if not keep[i]]
    check(rows == expected and len(rows) == 398 and db['cap'] == 348, 'Changed cohorts')
    return rows, np.concatenate(origin)


def learn(events, rows, blocks, predict, arm):
    params = list(blocks.parameters())
    sums = [np.zeros(tuple(p.shape), dtype=float) for p in params]
    trace = []
    for step, start in enumerate(range(0, len(rows), 4), 1):
        batch = rows[start:start + 4]
        blocks.zero_grad(set_to_none=True)
        losses = []
        for row in batch:
            i = row[0]
            loss = objective(predict(row), events[i], arm)
            check(torch.isfinite(loss).item(), 'Nonfinite loss')
            (loss / len(batch)).backward()
            losses.append([i, loss.item()])
        current = []
        with torch.no_grad():
            for p, g, radius in zip(params, sums, RADII, strict=True):
                g += p.grad.cpu().numpy()
                x, _ = project(g, radius * step / 100., 'Free')
                p.copy_(torch.as_tensor(x, dtype=p.dtype, device=p.device))
                current.append(float(np.linalg.norm(x)))
        if step in (1, 25, 50, 75, 100):
            print(arm, 'step', step, flush=True)
        trace.append(dict(step=step, losses=losses, norms=current))
    check(len(trace) == 100, 'Short schedule')
    return trace


def training_stats(z, labels, lengths):
    x = evaluate(z, labels, lengths)
    return dict(ndcg=float(x[:, 0].mean()), strict=float(x[:, 1].mean()),
                events=float(coverage(z, labels, lengths).mean()))


def run(out):
    db, sha, sizes, keep, doc, q0, d0 = source()
    rows, origin = cohort(db, sizes, keep)
    actual, sham, counts = build(db['grade'], rows)
    check(counts == [636, 558, 34828, 34133], 'Training events')
    cfg = base.setup()
    base.save(out / 'lock.json', dict(config=cfg, arms=ARMS, budget=sha, seed=SEED, permutation=22101,
                                     training=rows, counts=counts, radii=RADII, rows=np.flatnonzero(keep).tolist()))
    english, _ = base.english()
    del english
    gc.collect()
    torch.cuda.empty_cache()
    model, tok = base.multilingual()
    torch.manual_seed(SEED)
    blocks = attach(model)
    db['lex'] = torch.as_tensor(db['offset'], device='cuda', dtype=torch.float32)
    cache = {}

    def predict(row, build=False):
        return sum(score(model, tok, db, cache, row, build))

    @torch.no_grad()
    def zero():
        for p in blocks.parameters():
            p.zero_()

    @torch.no_grad()
    def endpoint(rows, build=False):
        return np.concatenate([predict(row, build).cpu().numpy() for row in rows])

    zero()
    z0 = endpoint(rows, True)
    check(np.array_equal(z0, origin), 'Training cohort replay')
    y = db['grade'][~doc]
    lengths = sizes[~keep]
    fits = dict(zero=training_stats(z0, y, lengths))
    files, cells = {}, {}
    for arm in ARMS:
        zero()
        trace = learn(sham if arm == 'Sham' else actual, rows, blocks, predict, arm)
        local = endpoint(rows)
        fits[arm] = training_stats(local, y, lengths)
        cells[arm] = [p.detach().cpu().numpy().copy() for p in blocks.parameters()]
        path = out / (arm + '-trace.json')
        base.save(path, dict(steps=trace))
        files[path.name] = digest(path)
        path = out / (arm + '-state.npz')
        with path.open('xb') as stream:
            np.savez(stream, fit=local, wo=cells[arm][0], lift=cells[arm][1])
        files[path.name] = digest(path)
        print('Trained', arm, flush=True)
    cache.clear()
    with torch.no_grad():
        encode(db, sizes, keep, doc, q0, d0, cells, blocks, model, tok, out, files)
    return dict(files=files, parent=PARENT, budget=sha, fit=fits,
                code={p.name: digest(p) for p in base.CODE.iterdir() if p.is_file()})


def encode(db, sizes, keep, doc, q0, d0, cells, blocks, model, tok, out, files):
    chunks = {k: ([], []) for k in ARMS}
    a = 0
    for i in range(0, len(sizes), 32):
        b = a + int(sizes[i:i + 32].sum())
        cache = {}
        for key in ('zero', *ARMS):
            for j, param in enumerate(blocks.parameters()):
                if key == 'zero':
                    param.zero_()
                else:
                    param.copy_(torch.from_numpy(cells[key][j]))
            q, d, _ = pair(model, tok, db, db['qs'][i:i + 32], db['docs'][a:b], cache, key == 'zero', False)
            q, d = (sparse.csr_matrix(v.cpu().numpy()) for v in (q, d))
            if key == 'zero':
                check((q != q0[i:i + 32]).nnz == 0 and (d != d0[a:b]).nnz == 0, 'Frozen drift')
            else:
                chunks[key][0].append(q[keep[i:i + 32]])
                chunks[key][1].append(d[doc[a:b]])
        a = b
        if i == 0 or (i + 32) % 256 == 0:
            print('Verified through', i + 32, a)
    for key, parts in chunks.items():
        for role, values, n in zip(('q', 'd'), parts, (1138, 18810), strict=True):
            matrix = sparse.vstack(values, format='csr')
            check(matrix.shape[0] == n, 'Missing rows')
            path = out / (key + '-' + role + '.npz')
            sparse.save_npz(path, matrix, compressed=False)
            files[path.name] = digest(path)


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
