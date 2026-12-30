"""L2.26a: compile frozen WeMM scores into mSlideOn document weights."""

import argparse
import fcntl
import os
import time
import traceback

import numpy as np
from scipy import sparse
import torch

from l1_encode import check, digest
from l12_witness import idle
from l2_angle_parent import DENSE
from l2_bank_eval import account, lexical, score
from l2_bank_run import W_SHA
from l2_exposure_run import dense_input
from l2_groups_run import cohort
from l2_merge_run import JUDGED, PARENT, source
from l2_metrics import describe
from l2_probe_run import BUDGET, read
from l2_projector import ARMS, check_primal, cycle, judge, project, store
import l2_screen as base


def original(rows):
    path = base.ROOT / 'results/w1501'
    audit = path.parent / 'vw1501'
    check(digest(audit / 'receipt.json') == read(audit / 'done.json')['receipt'] == JUDGED
          and not (audit / 'failure.json').exists(), 'L2.15 evaluation')
    rc = read(audit / 'receipt.json')
    check(rc['parent'] == PARENT and digest(audit / 'scores.npz') == rc['scores'], 'Scores')
    groups = read(path / 'lock.json')['groups']
    check(groups['A'] + groups['B'] == rows and all(len(groups[k]) == 199 for k in 'AB'), 'Rows')
    files = read(path / 'receipt.json')['files']
    cells = {}
    for key, other in zip('AB', 'BA', strict=True):
        name = other + 'zero'
        qs = np.array([i for i, _, _ in groups[key]])
        docs = np.concatenate([np.arange(a, b) for _, a, b in groups[key]])
        codes = []
        for role in ('q', 'd'):
            f = path / name / (role + '.npz')
            check(digest(f) == files[name][f.name], 'Changed source')
            m = sparse.load_npz(f)
            check(m.has_canonical_format and (m.data > 0.).all()
                  and np.array_equal(m.data, m.data.astype(np.float16)), 'Expected FP16')
            codes.append(m)
        cells[key] = (qs, docs, *codes)
    for role in (0, 1):
        check(not np.intersect1d(cells['A'][role], cells['B'][role]).size, 'Fold overlap')
    return cells, rc, audit / 'scores.npz'


def pack(d):
    n = np.diff(d.indptr)
    check(n.max() <= 348 and n.min() > 0, 'Document support')
    rows = np.repeat(np.arange(len(n)), n)
    col = np.arange(d.nnz) - d.indptr[rows]
    ids = np.zeros((len(n), 348), dtype=np.int64)
    value = np.zeros_like(ids, dtype=float)
    ids[rows, col], value[rows, col] = d.indices, d.data
    return ids, value


class Probe:
    """No target questions or labels in this interface."""

    def __init__(self, q, d, tq, td, scale, dense_scale, seed):
        self.q = torch.as_tensor(q.toarray().T.copy(), dtype=torch.double, device='cuda')
        self.tq = tq.astype(float)
        self.scale = scale
        self.dense_scale = dense_scale
        ref = self.tq @ td.astype(float).T / dense_scale - (q.astype(float) @ d.T).toarray() / scale
        self.intercept = ref.mean(1)
        self.perm = torch.as_tensor(cycle(len(tq), seed), device='cuda')
        self.parts = []
        self.mse = []
        self.seen = []
        self.errors = []

    def solve(self, d, td, smoke=False):
        ids, values = pack(d)
        values = torch.as_tensor(values, device='cuda')
        raw = self.q[torch.as_tensor(ids, device='cuda')].transpose(1, 2) / self.scale
        x = raw * values[:, None, :]
        t = td.astype(float) @ self.tq.T / self.dense_scale - self.intercept
        r = torch.as_tensor(t, device='cuda') - x.sum(2)
        a, visible, err, gap = project(x, r, self.perm)
        posted = store(values, a)
        if smoke:
            check_primal(x[0], r[0], a[0, :, 0])
            single = project(x[:1], r[:1], self.perm)[0]
            check(torch.equal(posted[:1], store(values[:1], single)), 'Batch mismatch')
        self.parts.append(posted[values > 0.].float().cpu().numpy())
        self.errors.append((err.item(), gap.item()))
        self.seen.append(visible.sum(1).cpu().numpy())
        after = raw @ (posted - values[:, :, None])
        metrics = torch.cat((r[:, :, None], x @ a - r[:, :, None], after - r[:, :, None]), 2)
        self.mse.append(metrics.square().mean(1).cpu().numpy())
        check(np.mean(np.concatenate(self.seen) > 0) >= .95, 'Insufficient visible support')

    def finish(self, d):
        data = np.concatenate(self.parts)
        check(data.shape == (d.nnz, len(ARMS)) and (data > 0.).all(), 'Support mismatch')
        seen = np.concatenate(self.seen)
        errors = np.max(self.errors, axis=0)
        mse = np.concatenate(self.mse).mean(0)
        names = ['zero'] + [k + s for s in ('_fit', '_stored') for k in ARMS]
        summary = dict(observable=int((seen > 0).sum()), observed=int(seen.sum()), postings=int(d.nnz),
                       normal=float(errors[0]), linear=float(errors[1]), mse=dict(zip(names, mse.tolist())))
        return dict(zip(ARMS, data.T.copy())), summary


def evaluate(key, target, db, teacher, lengths, doc_values, previous, path):
    dq, dd, ref, dc = teacher
    queries, titles, q, d = target
    sizes = lengths[queries]
    y = db['grade'][titles]
    row = np.repeat(np.arange(len(sizes)), sizes)
    diag = row, np.arange(len(titles))
    lex = lexical(db['docs'], [db['qs'][i] for i in queries], [db['docs'][j] for j in titles])
    c = read(BUDGET / 'receipt.json')['markets']['jp']['calibration']
    lx = (lex[0] @ lex[1].tocsc().T).toarray() * (c['alpha'] / c['scale']['lexical'])
    check(np.allclose(lx[diag], db['offset'][titles], rtol=1.e-6, atol=1.e-8), 'Lexical replay')
    dense = dq[queries].astype(float) @ dd[titles].astype(float).T
    check(np.allclose(dense[diag], ref[titles], rtol=1.e-5, atol=2.e-6), 'Teacher replay')
    dense /= dc['dense']
    table, stats, work, saved = {}, {}, {}, {}
    for name in ('zero', *ARMS, 'teacher', 'teacher_mix'):
        if name.startswith('teacher'):
            sem = dense
            matrix = sem if name == 'teacher' else sem + lx
            local = matrix[diag]
        else:
            updated = d.copy()
            if name != 'zero':
                updated.data = doc_values[name].copy()
            local = describe(q, updated, sizes)[0].astype(float) / db['scale'] + db['offset'][titles]
            sem = (q @ updated.tocsc().T).toarray().astype(float) / db['scale']
            matrix = sem + lx
            work[name] = account(q, updated, lex)
        error = sem - dense
        mse = ((error - error.mean(1, keepdims=True)) ** 2).mean(1)
        stats[name], (e, ndcg, strict) = score(matrix, local, y, sizes)
        stats[name]['mse'] = float(mse.mean())
        table[name] = dict(known=e, ndcg=ndcg, strict=strict, mse=mse)
        saved[name + '_local'] = local
        for metric, v in table[name].items():
            saved[name + '_' + metric] = v
    with np.load(path, allow_pickle=False) as f:
        check(np.array_equal(f[key + '_y'], y) and np.array_equal(f[key + '_sizes'], sizes)
              and np.array_equal(f[key + 'zero'], saved['zero_local'])
              and np.array_equal(f[key + 'zero_e'], saved['zero_known'], equal_nan=True)
              and previous['work'][key]['zero'] == work['zero'], 'L2.15 drift')
    return table, stats, work, dict(**saved, grade=y, sizes=sizes)


def run(out):
    db, sha, sizes, keep, _, _, _ = source()
    rows, _ = cohort(db, sizes, keep)
    cells, rc, audit = original(rows)
    check(digest(DENSE / 'receipt.json') == W_SHA, 'Dense reference')
    (dq, dd), ref, dc = dense_input(sizes)
    seeds = dict(A=22601, B=22602)
    base.save(out / 'lock.json', dict(parent=PARENT, audit=JUDGED, dense=W_SHA, budget=sha,
                                     seeds=seeds, arms=ARMS, rows=rows, width=348, probes=199))
    fit, compiled, table, stats, work, files = {}, {}, {}, {}, {}, {}
    pairs = [('A', 'B'), ('B', 'A')]
    solvers = {}
    for key, other in pairs:
        qs, ds, q, d = cells[key]
        solver = Probe(q, d, dq[qs], dd[ds], db['scale'], dc['dense'], seeds[key])
        solvers[key] = solver
        _, ids, _, codes = cells[other]
        solver.solve(codes[:32], dd[ids[:32]], smoke=True)
        print('Smoke', key, flush=True)
    for key, other in pairs:
        _, ids, _, codes = cells[other]
        solver = solvers[key]
        for a in range(32, len(ids), 64):
            solver.solve(codes[a:a + 64], dd[ids[a:a + 64]])
        compiled[key], fit[key] = solver.finish(codes)
        path = out / (key + '-postings.npz')
        with path.open('xb') as f:
            np.savez(f, **compiled[key])
        files[path.name] = digest(path)
        print('Stored', key, flush=True)
    for key, other in pairs:
        table[key], stats[key], work[key], saved = evaluate(
            key, cells[other], db, (dq, dd, ref, dc), sizes, compiled[key], rc, audit)
        path = out / (key + '-scores.npz')
        with path.open('xb') as f:
            np.savez(f, **saved)
        files[path.name] = digest(path)
        print('Verified', key, flush=True)
    return dict(**judge(table, work), fit=fit, stats=stats, work=work, files=files,
                budget=sha, dense=W_SHA, parent=PARENT, audit=JUDGED,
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
