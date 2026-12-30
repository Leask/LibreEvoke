"""L2.32: learn how much to read from an atom, not whether to read it."""

import argparse
import fcntl
import gc
import os
import time
import traceback

import numpy as np
from scipy import sparse
import torch
from torch.nn.functional import normalize

from l1_encode import check, digest
from l12_witness import idle
from l2_bank_eval import account, lexical, score
from l2_exposure import postings
from l2_merge_run import source
from l2_metrics import evaluate
from l2_probe import forward
from l2_probe_run import BUDGET, read
import l2_screen as base
from l2_tokenflux_fit_run import pruning, WEIGHT
from l2_winner import ARMS, RADIUS, assess, condition, emit, problem, solve


def gpu(x):
    return torch.as_tensor(x, device='cuda', dtype=torch.float64)


@torch.no_grad()
def witnesses(out, qs, q):
    english, _ = base.english()
    del english
    gc.collect()
    torch.cuda.empty_cache()
    model, tok = base.multilingual()
    head = model.head
    check(model.settings['token_k'] == 32 and head.lift.bias is None, 'Head')
    e = normalize(head.W_enc.T.float() @ head.lift.weight.float(), dim=1)
    check(e.shape == (q.shape[1], 128), 'Pullback')
    h, z = [], []

    def capture(module, args, value):
        h.append(args[0].float())
        z.append(value.float())

    hook = head.register_forward_hook(capture)
    winner, special, ties, vectors = [], [], [], []
    try:
        for a in range(0, len(qs), 16):
            batch = base.tokens(model, tok, qs[a:a + 16], 'query')
            h.clear()
            z.clear()
            code, support, clipped = forward(model, batch, 'query', 64)
            check(not clipped.item() and np.array_equal(code.cpu().numpy(), q[a:a + 16].toarray()),
                  'Frozen query drift')
            hidden = normalize(torch.cat(h), dim=1).cpu().numpy()
            mask = batch.attention_mask.bool()
            ids = support.token_ids
            logits = torch.cat(z).gather(1, ids)
            acts = (logits.relu() * head.gate_relu_phi[ids].float().relu()).cpu().numpy()
            atoms = ids.cpu().numpy()
            tokens = batch.input_ids[mask].cpu().numpy()
            owners = support.owners.cpu().numpy()
            for k in range(len(code)):
                loc = np.flatnonzero(owners == k)
                row = q[a + k]
                which = atoms[loc, :, None] == row.indices
                values = np.where(which, acts[loc, :, None], 0.).max(1)
                maximum = values.max(0)
                check(np.array_equal(maximum.astype(np.float16), row.data), 'Winner value drift')
                pos = values.argmax(0)
                index = loc[pos]
                winner.append(pos)
                special.append((pos == 1) | np.isin(tokens[index], tok.all_special_ids))
                ties.append((values == maximum).sum(0) > 1)
                vectors.append(hidden[index])
            if a == 16:
                check(len(winner) == 32, 'Prefix')
                print('Frozen 32 queries and maxima reproduced', flush=True)
    finally:
        hook.remove()
    data = dict(winner=np.concatenate(winner), special=np.concatenate(special), tie=np.concatenate(ties),
                hidden=np.concatenate(vectors), basis=e.cpu().numpy(), ids=q.indices, ptr=q.indptr)
    with (out / 'features.npz').open('xb') as f:
        np.savez(f, **data)
    return data


def prepare(whole, data, mask, d, rng):
    sub = whole[mask]
    docs, cut = pruning(sub, d)
    x = cut(sub)
    n = int(mask.sum())
    ids = np.zeros((n, 64), dtype=np.int64)
    weights = np.zeros_like(ids, dtype=np.float32)
    pos = np.zeros_like(ids)
    order = np.tile(np.arange(64), (n, 1))
    for k, row in enumerate(np.flatnonzero(mask)):
        selected = x[k]
        length = selected.nnz
        check(0 < length <= 64, 'Empty route')
        src = whole[row].indices
        ix = np.searchsorted(src, selected.indices)
        check(np.array_equal(src[ix], selected.indices), 'Foreign coordinate')
        pos[k, :length] = whole.indptr[row] + ix
        ids[k, :length] = selected.indices
        weights[k, :length] = selected.data
        order[k, :length] = rng.permutation(length)
    active = weights > 0
    h = gpu(data['hidden'][pos])
    e = gpu(data['basis'][ids])
    ok = torch.as_tensor(active, device='cuda')
    for value in (e, h):
        check((value.norm(dim=2)[ok] - 1.).abs().max().item() < 1.e-5, 'Feature norm')
    stats = {k: float(data[k][pos[active]].mean()) for k in ('special', 'tie')}
    return x, docs, ids, gpu(weights), normalize(h, dim=2), normalize(e, dim=2), ok, order, stats


def apply(x, w, h, e, active, order, arm, matrix):
    field = condition(arm, h, active, torch.as_tensor(order, device='cuda'))
    result = emit(w, field, e, matrix)
    check((result.sum(1) - w.sum(1)).abs().max().item() < 1.e-8
          and (result >= w * (.75 - 1.e-8)).all().item()
          and (result <= w * (1.25 + 1.e-8)).all().item(), 'Magnitude')
    rounded = result.half().double()
    check(torch.equal(rounded > 0, active) and torch.isfinite(rounded).all().item(), 'Route')
    z = x.copy()
    z.data[:] = rounded[active].cpu().numpy()
    error = (rounded.sum(1) / w.sum(1) - 1.).abs().max().item()
    return z, dict(mass_error=error, changed=int((z.data != x.data).sum()))


def run(out):
    cfg = base.setup()
    check(cfg['transformers'] == '5.3.0', 'Environment')
    db, sha, sizes, keep, doc, q0, d0 = source()
    q0.sort_indices()
    d0.sort_indices()
    old = out.parent / 's2401'
    ref = read(old / 'receipt.json')
    check(WEIGHT == digest(old / 'receipt.json') == read(old / 'done.json')['receipt']
          and digest(old / 'scores.npz') == ref['scores'] and not (old / 'failure.json').exists(),
          'Weight reference')
    base.save(out / 'lock.json', dict(config=cfg, budget=sha, weight=WEIGHT, seed=23201, radius=RADIUS,
                                     arms=ARMS, rows=np.flatnonzero(~keep).tolist()))
    data = witnesses(out, db['qs'][:len(keep)], q0)
    gc.collect()
    torch.cuda.empty_cache()
    rng = np.random.default_rng(23201)
    matrices, fitted, logs, stats, table, work = {}, {}, {}, {}, {}, {}
    rounding, metadata = {}, {}
    for stage, mask, sel in [('fit', ~keep, ~doc), ('rest', keep, doc)]:
        y, n = db['grade'][sel], sizes[mask]
        offset = db['offset'][sel]
        q, d = q0[mask], d0[sel]
        x, v, ids, w, h, e, active, order, info = prepare(q0, data, mask, d, rng)
        metadata[stage] = info
        rounding[stage] = {}
        rep = np.repeat(np.arange(len(n)), n)
        traffic = postings(x, v)
        if stage == 'fit':
            observed = v[np.repeat(np.arange(len(y)), 64), ids[rep].ravel()]
            witnesses_by_doc = np.asarray(observed).reshape(len(y), 64)
            loss, pairs = problem(n, y, gpu(witnesses_by_doc), gpu(offset), db['scale'])
            check(pairs == 34828 and len(n) == 398 and len(y) == 7055, 'Fit rows')
            for arm in ARMS:
                field = condition(arm, h, active, torch.as_tensor(order, device='cuda'))
                matrix, logs[arm] = solve(w, field, e, loss, arm == 'Reverse')
                check(matrix.norm() <= RADIUS + 1.e-8, 'Radius')
                matrices[arm] = matrix
            with (out / 'state.npz').open('xb') as f:
                np.savez(f, **{arm: m.cpu().numpy() for arm, m in matrices.items()})
            base.save(out / 'trace.json', logs)
            print('Completed all fits', flush=True)
        else:
            c = read(BUDGET / 'receipt.json')['markets']['jp']['calibration']
            lex = lexical(db['docs'], [db['qs'][i] for i in np.flatnonzero(mask)],
                          [db['docs'][j] for j in np.flatnonzero(sel)])
            lx = (lex[0] @ lex[1].tocsc().T).toarray() * (c['alpha'] / c['scale']['lexical'])
        saved = dict(sizes=n, grade=y, order=order, visits=traffic)
        for arm in ('zero', 'Weight', *ARMS):
            u, docs = (q, d) if arm == 'zero' else (x, v)
            if arm in matrices:
                u, diag = apply(x, w, h, e, active, order, arm, matrices[arm])
                rounding[stage][arm] = diag
                check((u.sign() != x.sign()).nnz == 0 and np.array_equal(postings(u, docs), traffic), 'Work')
                saved[arm + '_values'] = u.data
            raw = np.asarray(u[rep].multiply(docs).sum(axis=1)).ravel().astype(float)
            own = raw / db['scale'] + offset
            saved[arm] = own
            if stage == 'fit':
                scores = evaluate(own, y, n)
                fitted[arm] = dict(ndcg=float(scores[:, 0].mean()), strict=float(scores[:, 1].mean()))
                if arm == 'Weight':
                    check(np.allclose(own, (gpu(witnesses_by_doc) * w[rep]).sum(1).cpu().numpy()
                                      / db['scale'] + offset, rtol=1.e-5, atol=2.e-6), 'Fit replay')
            else:
                grid = (u @ docs.tocsc().T).toarray().astype(float) / db['scale'] + lx
                stats[arm], table[arm] = score(grid, own, y, n)
                work[arm] = account(u, docs, lex)
                saved[arm + '_e'] = table[arm][0]
                del grid
                if arm in ('Weight', 'zero'):
                    with np.load(old / 'scores.npz', allow_pickle=False) as f:
                        check(np.array_equal(own, f[arm]) and
                              np.array_equal(table[arm][0], f[arm + '_e'], equal_nan=True), 'Replay')
                else:
                    check(work[arm] == work['Weight'], 'Accounting')
        with (out / (stage + '.npz')).open('xb') as f:
            np.savez(f, **saved)
    return dict(**assess(table, fitted), fit=fitted, stats=stats, work=work, rounding=rounding,
                winners=metadata, weight=WEIGHT, budget=sha,
                files={p.name: digest(p) for p in out.iterdir() if p.is_file() and p.name != 'lock.json'},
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
