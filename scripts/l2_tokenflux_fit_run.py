"""L2.30b: direct pre-pooling evidence training against a fixed compressed index."""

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
from l2_bank_eval import account, lexical, score
from l2_groups_run import cohort
from l2_merge_run import source
from l2_metrics import evaluate
from l2_probe import forward
from l2_probe_run import BUDGET, read, SEED
from l2_rank import attach, project, RADII
from l2_spend import D, Q, features, select
from l2_tokenflux_fit import ARMS, assess, cosine, objective, pieces
import l2_screen as base

PARENT = 'd2658771b17f897118ef9a39668dc412cd0dea010f6cdcb5cec80b7dfefa36c6'
WEIGHT = 'c47035152840ba4a00eba89b36647f5039b307f3d03d79dbd7502056dc1ac679'


def cuda(x):
    return torch.as_tensor(x, dtype=torch.float32, device='cuda')


def inputs(path, sha, rows, batches):
    receipt = read(path / 'receipt.json')
    lock = read(path / 'lock.json')
    check(not (path / 'failure.json').exists() and
          digest(path / 'receipt.json') == read(path / 'done.json')['receipt'] == PARENT
          and receipt['lock'] == digest(path / 'lock.json') and receipt['advance']
          and lock['budget'] == sha and lock['rows'] == rows, 'Teacher roster')
    for key, value in receipt['files'].items():
        check(digest(path / key) == value, 'Teacher artifact')
    with np.load(path / 'flux.npz', allow_pickle=False) as f:
        data = dict(f)
    result = []
    offset = position = title = 0
    rng = np.random.default_rng(23002)
    for row, (i, a, b) in enumerate(rows):
        m = int(data['counts'][row])
        width = b - a
        section = slice(position, position + m)
        pos = data['coords'][section, 0]
        ids = data['token_ids'][section]
        batch = batches[i // 16]
        slots = torch.as_tensor(pos, device='cuda')
        check(np.array_equal(batch.input_ids[i % 16, slots].cpu().numpy(), ids)
              and (pos > 1).all() and len(set(pos)) == m
              and batch.attention_mask[i % 16, slots].bool().all().item(), 'Misaligned content')
        start = batch.attention_mask[:i % 16].sum()
        if data['eligible'][row]:
            t = data['values'][offset:offset + m * width].reshape(m, width)
            check(np.linalg.norm(t) > 1.e-6 and abs(t.sum(0)).max() < 1.e-9
                  and abs(t.sum(1)).max() < 1.e-9, 'Interaction')
            entry = (start + slots, cuda(t), torch.as_tensor(rng.permutation(m), device='cuda'))
        else:
            entry = None
        result.append((entry, cuda(data['full'][title:title + width])))
        offset += m * width
        position += m
        title += width
    check(position == len(data['coords']) == receipt['positions'] and offset == len(data['values'])
          and title == len(data['full']) and sum(x is not None for x, _ in result) == receipt['eligible'],
          'Truncated supervision')
    return result


def pruning(q, d):
    df, attrs = features(q, d)
    theta = np.zeros(2)
    docs = select(d, df, attrs, theta, D)

    def cut(q):
        return select(q, df, attrs, theta, Q)

    return docs, cut


def fit(out, model, blocks, batches, rows, target, q0, d0, keep, doc, db, sizes):
    d, cut = pruning(q0[~keep], d0[~doc])
    docs = cuda(d.toarray())
    offset = cuda(db['offset'][~doc])
    grades = torch.as_tensor(db['grade'][~doc], device='cuda')
    n = sizes[~keep]
    ends = n.cumsum()
    zref = cut(q0[~keep])
    logs = []

    def record(module, args, value):
        logs.append(value)

    def query(batch):
        logs.clear()
        q, support, _ = forward(model, batches[batch], 'query', 64)
        logits = torch.cat(logs)
        logs.clear()
        if not torch.equal(support.owners, torch.arange(len(q), device='cuda').repeat_interleave(
                batches[batch].attention_mask.sum(1).long())):
            raise ValueError('Token owner drift')
        return q, logits, support

    def terms(state, row):
        i = rows[row][0]
        end = ends[row]
        s = slice(end - n[row], end)
        q, logits, support = state
        x = q[i % 16]
        selected = cut(sparse.csr_matrix(x.detach().cpu().numpy()[None, :]))
        ids = torch.as_tensor(selected.indices.astype(np.int64), device=x.device)
        sem = docs[s][:, ids] @ x[ids] / db['scale']
        item, full = target[row]
        part = t = perm = None
        if item is not None:
            slots, t, perm = item
            check((support.owners[slots] == i % 16).all().item(), 'Cross-query evidence')
            part = pieces(logits, support.token_ids, model.head.gate_relu_phi, slots, docs[s], db['scale'])
        return sem + offset[s], sem, grades[s], full, part, t, perm

    @torch.no_grad()
    def measure(verify=False):
        own, aligned = [], []
        last = -1
        for row, (i, _, _) in enumerate(rows):
            if last != i // 16:
                last = i // 16
                state = query(last)
                if verify:
                    frozen = sparse.csr_matrix(state[0].cpu().numpy())
                    check((frozen != q0[last * 16:last * 16 + 16]).nnz == 0, 'Baseline drift')
            values = terms(state, row)
            own.append(values[0].cpu().numpy())
            if values[4] is not None:
                aligned.append(cosine(values[4], values[5]).item())
        local = np.concatenate(own)
        check(np.isfinite(local).all() and np.isfinite(aligned).all(), 'Endpoint')
        if verify:
            ref = np.asarray(zref[np.repeat(np.arange(len(n)), n)].multiply(d).sum(axis=1)).ravel()
            check(np.allclose(local, ref / db['scale'] + db['offset'][~doc], atol=3.e-6, rtol=1.e-5),
                  'Q pruning replay')
        return local, np.array(aligned)

    def smoke():
        for index, (item, _) in enumerate(target[:32]):
            if item is None:
                continue
            vals = terms(query(rows[index][0] // 16), index)
            grad = torch.autograd.grad(cosine(vals[4], vals[5]), params)
            norms = [v.norm().item() for v in grad]
            check(np.isfinite(norms).all(), 'Nonfinite token gradient')
            if min(norms) > 0:
                return dict(row=index, norms=norms)
        raise ValueError('No token gradient on prefix')

    handle = model.head.register_forward_hook(record)
    params = list(blocks.parameters())
    learned, fit_scores, saved, trace = {}, {}, {}, {}
    try:
        norms = smoke()
        print('Token gradients', norms, flush=True)
        for arm in ('Weight', *ARMS):
            with torch.no_grad():
                for p in params:
                    p.zero_()
            if arm != 'Weight':
                sums = [np.zeros(tuple(p.shape), dtype=float) for p in params]
                steps = []
                for step, start in enumerate(range(0, len(rows), 4), 1):
                    states, losses = {}, []
                    blocks.zero_grad(set_to_none=True)
                    for row in range(start, min(start + 4, len(rows))):
                        batch = rows[row][0] // 16
                        if batch not in states:
                            states[batch] = query(batch)
                        losses.append(objective(arm, *terms(states[batch], row)))
                    loss = torch.stack(losses).mean()
                    check(torch.isfinite(loss).item(), 'Nonfinite loss')
                    loss.backward()
                    steps.append(loss.item())
                    del states, losses, loss
                    with torch.no_grad():
                        for g, p, radius in zip(sums, params, RADII, strict=True):
                            g += p.grad.cpu().numpy()
                            value, _ = project(g, radius * step / 100., 'Free')
                            p.copy_(torch.from_numpy(value))
                check(len(steps) == 100, 'Schedule')
                trace[arm] = steps
                learned[arm] = [p.detach().cpu().numpy().copy() for p in params]
                with (out / (arm + '-state.npz')).open('xb') as f:
                    np.savez(f, *learned[arm])
            local, aligned = measure(arm == 'Weight')
            saved[arm], saved[arm + '_cos'] = local, aligned
            scores = evaluate(local, db['grade'][~doc], n)
            fit_scores[arm] = dict(cos=float(aligned.mean()), ndcg=float(scores[:, 0].mean()),
                                   strict=float(scores[:, 1].mean()))
            print('Endpoint', arm, fit_scores[arm], flush=True)
    finally:
        handle.remove()
    base.save(out / 'trace.json', trace)
    with (out / 'train.npz').open('xb') as f:
        np.savez(f, **saved)
    return learned, fit_scores, norms


@torch.no_grad()
def transfer(out, model, blocks, batches, learned, db, sizes, keep, doc, q0, d0):
    old = out.parent / 's2401'
    rc = read(old / 'receipt.json')
    check(digest(old / 'receipt.json') == read(old / 'done.json')['receipt'] == WEIGHT
          and not (old / 'failure.json').exists() and digest(old / 'scores.npz') == rc['scores'],
          'Weight reference')
    q, d = q0[keep], d0[doc]
    docs, cut = pruning(q, d)
    c = read(BUDGET / 'receipt.json')['markets']['jp']['calibration']
    lex = lexical(db['docs'], [db['qs'][i] for i in np.flatnonzero(keep)],
                  [db['docs'][j] for j in np.flatnonzero(doc)])
    lx = (lex[0] @ lex[1].tocsc().T).toarray() * (c['alpha'] / c['scale']['lexical'])
    stats, table, work, empty = {}, {}, {}, {}
    y, n = db['grade'][doc], sizes[keep]
    saved = dict(grade=y, sizes=n)
    for arm in ('zero', 'Weight', *ARMS):
        raw = q
        if arm in learned:
            for p, value in zip(blocks.parameters(), learned[arm], strict=True):
                p.copy_(torch.from_numpy(value))
            parts = []
            for idx, batch in batches.items():
                which = keep[idx * 16:idx * 16 + 16]
                if which.any():
                    values = forward(model, batch, 'query', 64)[0].cpu().numpy()
                    parts.append(sparse.csr_matrix(values[which]))
            raw = sparse.vstack(parts, format='csr')
        x, v = (raw, d) if arm == 'zero' else (cut(raw), docs)
        check(x.shape == q.shape and np.diff(x.indptr).max() <= 64, 'Query roster')
        if arm in learned:
            sparse.save_npz(out / (arm + '-q.npz'), x, compressed=False)
        repeated = x[np.repeat(np.arange(len(n)), n)]
        z = np.asarray(repeated.multiply(v).sum(axis=1)).ravel().astype(float)
        own = z / db['scale'] + db['offset'][doc]
        matrix = (x @ v.tocsc().T).toarray().astype(float) / db['scale'] + lx
        stats[arm], table[arm] = score(matrix, own, y, n)
        work[arm] = account(x, v, lex)
        empty[arm] = int((np.diff(x.indptr) == 0).sum())
        saved[arm], saved[arm + '_e'] = own, table[arm][0]
        if arm in ('zero', 'Weight'):
            with np.load(old / 'scores.npz', allow_pickle=False) as f:
                check(np.array_equal(f['sizes'], n) and np.array_equal(f['grade'], y)
                      and np.array_equal(f[arm], own) and np.array_equal(f[arm + '_e'], table[arm][0], equal_nan=True)
                      and all(rc['work'][arm][k] == value for k, value in work[arm].items()), 'Replay')
        del matrix
        print('Judged', arm, flush=True)
    with (out / 'scores.npz').open('xb') as f:
        np.savez(f, **saved)
    return stats, table, work, empty


def run(out):
    cfg = base.setup()
    check(cfg['transformers'] == '5.3.0', 'Student environment')
    db, sha, sizes, keep, doc, q0, d0 = source()
    q0.sort_indices()
    d0.sort_indices()
    rows, _ = cohort(db, sizes, keep)
    english, _ = base.english()
    del english
    gc.collect()
    torch.cuda.empty_cache()
    model, tok = base.multilingual()
    check(model.settings['token_k'] == 32, 'Token cap')
    torch.manual_seed(SEED)
    blocks = attach(model)
    batches = {i // 16: base.tokens(model, tok, db['qs'][i:i + 16], 'query')
               for i in range(0, len(sizes), 16)}
    target = inputs(out.parent / 'f3002', sha, rows, batches)
    base.save(out / 'lock.json', dict(parent=PARENT, weight=WEIGHT, budget=sha, config=cfg,
                                     arms=ARMS, seed=SEED, shuffle=23002, rows=rows, radii=RADII))
    learned, fitted, norms = fit(out, model, blocks, batches, rows, target, q0, d0, keep, doc, db, sizes)
    stats, table, work, empty = transfer(out, model, blocks, batches, learned, db, sizes, keep, doc, q0, d0)
    decision = assess(table, {k: v['cos'] for k, v in fitted.items()}, work, empty)
    return dict(**decision, stats=stats, fit=fitted, work=work, empty=empty, gradients=norms,
                parent=PARENT, weight=WEIGHT, budget=sha,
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
