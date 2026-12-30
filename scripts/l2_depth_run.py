"""L2.35: retrieve from every fit title while updating only the query side."""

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
from l2_bipolar_run import inputs, local
from l2_depth import ARMS, bandwidth, decide, depth, errors, losses, smooth, targets
from l2_groups_run import cohort
from l2_keyrank_run import controls, PARENT
from l2_probe import forward
from l2_probe_run import BUDGET, read, SEED
from l2_rank import attach, project, RADII
import l2_screen as base
from l2_tokenflux_fit_run import cuda, pruning, WEIGHT

HUMAN = 'bd3c6d2d3d256b4e113ef3472415b25348a541620e84de597339ec28c7313d3e'


def reuse(folder, sha):
    r = read(folder / 'receipt.json')
    check(not (folder / 'failure.json').exists() and digest(folder / 'receipt.json') ==
          read(folder / 'done.json')['receipt'] == HUMAN and digest(folder / 'lock.json') == r['lock']
          and r['budget'] == sha and r['weight'] == WEIGHT, 'Human control')
    for filename, h in r['code'].items():
        check(digest(base.CODE / filename) == h, 'Changed human code')
    for name in ('Human-q.npz', 'Human-state.npz', 'scores.npz', 'train.npz'):
        check(digest(folder / name) == r['files'][name], 'Changed human artifact')
    with np.load(folder / 'Human-state.npz', allow_pickle=False) as f:
        human = [f['arr_0'], f['arr_1']]
    return human, sparse.load_npz(folder / 'Human-q.npz')


def load(blocks, state):
    with torch.no_grad():
        for p, u in zip(blocks.parameters(), state, strict=True):
            p.copy_(torch.from_numpy(u))


@torch.no_grad()
def encode(model, batches, mask):
    rows = []
    for k, batch in batches.items():
        take = mask[16 * k:16 * k + 16]
        if take.any():
            values = forward(model, batch, 'query', 64)[0].cpu().numpy()
            rows.append(sparse.csr_matrix(values[take]))
    return sparse.vstack(rows, format='csr')


def validate(z, n, ranks):
    for scores, length, end in list(zip(z, n, n.cumsum(), strict=True))[:32]:
        a = end - length
        bg = np.r_[scores[:a], scores[end:]]
        ref = np.asarray([np.log1p((bg > x).sum() + .5 * (bg == x).sum()) for x in scores[a:end]])
        check(np.allclose(ref, ranks[a:end], rtol=0., atol=1.e-14), 'External counts')


def learn(model, blocks, batches, rows, pool, scale, out):
    n, y, z, teacher, weight, lex, d, cut = pool
    temp = bandwidth(z, n)
    instructions, shuffle = targets(weight, teacher, y, n)
    with (out / 'targets.npz').open('xb') as f:
        np.savez(f, temp=temp, shuffle=shuffle, **instructions)
    docs, bias, start = cuda(d.toarray()), cuda(lex), cuda(z)
    labels = torch.as_tensor(y, device='cuda')
    targets_gpu = {k: cuda(value) for k, value in instructions.items()}
    ends = n.cumsum()
    reference = [smooth(scores, b - size, b, t) for scores, size, b, t in zip(
        start, n, ends, temp, strict=True)]
    params = list(blocks.parameters())

    def parts(q, j, arm):
        a, b = ends[j] - n[j], ends[j]
        key = cut(sparse.csr_matrix(q.detach().cpu().numpy()[None, :]))
        ids = torch.as_tensor(key.indices.astype(np.int64), device=q.device)
        check(len(ids) > 0, 'Empty training query')
        values = docs.index_select(1, ids) @ q[ids] / scale + bias[j]
        return losses(values, a, b, labels[a:b], temp[j], reference[j], targets_gpu[arm][a:b])

    def gradient():
        for j, (idx, _, _) in enumerate(rows[:32]):
            q = forward(model, batches[idx // 16], 'query', 64)[0][idx % 16]
            extra = parts(q, j, 'Depth')[1]
            grad = torch.autograd.grad(extra, params)
            norms = [p.norm().item() for p in grad]
            if min(norms) > 0 and np.isfinite(norms).all():
                return dict(row=j, norms=norms)
        raise ValueError('Missing depth gradient')

    smoke = gradient()
    print('Depth gradients', smoke, flush=True)
    learned, trace = {}, {}
    for arm in ARMS:
        with torch.no_grad():
            for p in params:
                p.zero_()
        sums = [np.zeros(tuple(p.shape), dtype=float) for p in params]
        steps = []
        for step, first in enumerate(range(0, len(rows), 4), 1):
            states, terms = {}, []
            blocks.zero_grad(set_to_none=True)
            for j in range(first, min(first + 4, len(rows))):
                batch, offset = divmod(rows[j][0], 16)
                if batch not in states:
                    states[batch] = forward(model, batches[batch], 'query', 64)[0]
                terms.append(torch.stack(parts(states[batch][offset], j, arm)))
            h, aux = torch.stack(terms).mean(0)
            loss = h + .5 * aux
            check(torch.isfinite(loss).item(), 'Loss')
            loss.backward()
            steps.append([h.item(), aux.item()])
            del states, terms, h, aux, loss
            with torch.no_grad():
                for g, p, radius in zip(sums, params, RADII, strict=True):
                    g += p.grad.cpu().numpy()
                    value, _ = project(g, radius * step / 100., 'Free')
                    p.copy_(torch.from_numpy(value))
        check(len(steps) == 100, 'Training schedule')
        trace[arm] = steps
        learned[arm] = [p.detach().cpu().numpy().copy() for p in params]
        with (out / (arm + '-state.npz')).open('xb') as f:
            np.savez(f, *learned[arm])
        print('Finished training', arm, flush=True)
    base.save(out / 'trace.json', trace)
    target = instructions['Depth']
    summary = dict(gradient=smoke, moved=int((target != instructions['Sham']).sum()),
                   up=int((target < 0).sum()), down=int((target > 0).sum()),
                   bandwidth=np.percentile(temp, [0, 50, 100]).tolist())
    return learned, summary


def run(out):
    cfg = base.setup()
    check(cfg['transformers'] == '5.3.0', 'Student environment')
    db, sha, sizes, keep, doc, q0, d0, tq, td, _, _, _ = inputs()
    rows, _ = cohort(db, sizes, keep)
    prior = out.parent / 'g3001'
    human, old_queries = reuse(prior, sha)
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
    base.save(out / 'lock.json', dict(human=HUMAN, parent=PARENT, weight=WEIGHT, budget=sha,
                                     config=cfg, arms=ARMS, seed=SEED, shuffle=23501, rows=rows, radii=RADII))
    scale = db['scale']
    c = read(BUDGET / 'receipt.json')['markets']['jp']['calibration']
    measured, work, empty, changes, table = {}, {}, {}, {}, {}
    zero = [np.zeros(tuple(p.shape), dtype=np.float32) for p in blocks.parameters()]
    for name, mask, sel in [('fit', ~keep, ~doc), ('rest', keep, doc)]:
        y, n = db['grade'][sel], sizes[mask]
        fit = name == 'fit'
        frozen = controls(out.parent / 'p3301', name, n, y)
        q, d = q0[mask], d0[sel]
        load(blocks, zero)
        check((encode(model, batches, mask) != q).nnz == 0, 'Original query codes')
        v, cut = pruning(q, d)
        anchor = cut(q)
        lex = lexical(db['docs'], [db['qs'][i] for i in np.flatnonzero(mask)],
                      [db['docs'][i] for i in np.flatnonzero(sel)])
        lx = (lex[0] @ lex[1].tocsc().T).toarray() * (c['alpha'] / c['scale']['lexical'])
        matrix = tq[mask] @ td[sel].T
        teacher = depth(matrix, n)
        validate(matrix, n, teacher)
        metrics, ref = score(matrix, frozen['WeMM'], y, n)
        del matrix
        stats = {'WeMM': dict(**metrics, error=0.)}
        saved = dict(sizes=n, grade=y, WeMM=frozen['WeMM'], WeMM_e=ref[0], WeMM_rank=teacher)
        if not fit:
            table['WeMM'] = (*ref, np.zeros(len(n)))
            check(np.array_equal(ref[0], frozen['WeMM_e'], equal_nan=True), 'Teacher exposure')
        if fit:
            z = (anchor @ v.tocsc().T).toarray().astype(float) / scale + lx
            initial = depth(z, n)
            validate(z, n, initial)
            score(z, frozen['Weight'], y, n)
            pool = (n, y, z, teacher, initial, lx, v, cut)
            learned, summary = learn(model, blocks, batches, rows, pool, scale, out)
            learned['Human'] = human
            locked = {k: digest(out / (k + '-state.npz')) for k in ARMS}
        else:
            for arm, h in locked.items():
                check(digest(out / (arm + '-state.npz')) == h, 'Training artifact drift')
        for arm in ('zero', 'Weight', 'Human', *ARMS):
            x, docs = (q, d) if arm == 'zero' else (anchor, v)
            if arm in learned:
                if not fit and arm == 'Human':
                    x = old_queries
                else:
                    load(blocks, learned[arm])
                    x = cut(encode(model, batches, mask))
                sparse.save_npz(out / (name + '-' + arm + '.npz'), x, compressed=False)
            own = local(x, docs, n, scale, db['offset'][sel])
            grid = (x @ docs.tocsc().T).toarray().astype(float) / scale + lx
            metrics, result = score(grid, own, y, n)
            actual = depth(grid, n)
            del grid
            error = errors(actual, teacher, n)
            stats[arm] = dict(**metrics, error=float(error.mean()))
            saved[arm], saved[arm + '_e'], saved[arm + '_rank'] = own, result[0], actual
            if arm in ('zero', 'Weight'):
                check(np.array_equal(own, frozen[arm]), 'Frozen scores')
                if not fit:
                    check(np.array_equal(result[0], frozen[arm + '_e'], equal_nan=True), 'Frozen exposure')
            if arm == 'Human':
                with np.load(prior / ('train.npz' if fit else 'scores.npz'), allow_pickle=False) as f:
                    check(np.allclose(own, f[arm], atol=3.e-6, rtol=1.e-5), 'Human scores')
                    if not fit:
                        check(np.array_equal(result[0], f[arm + '_e'], equal_nan=True), 'Human exposure')
            if not fit:
                table[arm] = (*result, error)
                work[arm] = account(x, docs, lex)
                empty[arm] = int((np.diff(x.indptr) == 0).sum())
                same = x.sign().multiply(anchor.sign()).getnnz(axis=1)
                changes[arm] = dict(added=int(x.nnz - same.sum()), lost=int(anchor.nnz - same.sum()),
                                    overlap=int(same.sum()))
            print('Evaluated', name, arm, stats[arm], flush=True)
        measured[name] = stats
        with (out / (name + '.npz')).open('xb') as f:
            np.savez(f, **saved)
    decision = decide(table, measured['fit'], work, empty)
    return dict(**decision, fit=measured['fit'], stats=measured['rest'], summary=summary, work=work,
                empty=empty, changes=changes, parent=PARENT, human=HUMAN, budget=sha,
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
