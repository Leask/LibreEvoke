"""L2.36: direct retrieval training on rated lists, retaining frozen documents."""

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
from l2_bipolar_run import local
from l2_crossings import ARMS, CONTROL, accounting, covariance, decide, direction
from l2_depth_run import encode, load
from l2_groups_run import cohort
from l2_merge_run import source
from l2_metrics import evaluate
from l2_probe import forward
from l2_probe_run import BUDGET, read, SEED
from l2_rank import attach, project, RADII
import l2_screen as base
from l2_tokenflux_fit_run import cuda, pruning, WEIGHT

PARENT = '41d9c24c4dd17ca3d59f681b5236ecca9f41855a40b9358b211aeb32c3029921'


def previous(folder, sha):
    record = read(folder / 'receipt.json')
    check(not (folder / 'failure.json').exists() and digest(folder / 'receipt.json')
          == read(folder / 'done.json')['receipt'] == PARENT
          and digest(folder / 'lock.json') == record['lock'] and record['budget'] == sha, 'Parent')
    check(read(folder / 'lock.json')['weight'] == WEIGHT, 'Changed baseline')
    for name, h in record['code'].items():
        check(digest(base.CODE / name) == h, 'Changed dependency: ' + name)
    return record


def panel(folder, record, stage, sizes, labels):
    name = stage + '.npz'
    check(digest(folder / name) == record['files'][name], 'Panel drift')
    with np.load(folder / name, allow_pickle=False) as f:
        data = dict(f)
    check(np.array_equal(sizes, data['sizes']) and np.array_equal(labels, data['grade']), 'Judgment drift')
    return data


def geometry(frozen, x, v, bias, scale):
    n, y = frozen['sizes'], frozen['grade']
    check(len(n) == 398 and n.sum() == 7055, 'Not A+B')
    change = frozen['Human'] - frozen['Weight']
    tau2 = float(np.mean([z.var(ddof=1) for z in np.split(change, n.cumsum()[:-1])]))
    groups = []
    fallback = pairs = 0
    for row, (width, b) in enumerate(zip(n, n.cumsum(), strict=True)):
        a = b - width
        grades = y[a:b]
        pairs += int((grades[:, None] > grades).sum())
        idx = x[row].indices
        features = v[a:b, idx].toarray().astype(float) * x[row].data / scale
        check(np.allclose(features.sum(1) + bias[a:b], frozen['Weight'][a:b], atol=3.e-6, rtol=1.e-5),
              'Frozen decomposition')
        fallback += int(not np.ptp(features, axis=0).any())
        matrices = {arm: covariance(features, tau2, row, arm) for arm in ARMS}
        if row < 32:
            for arm, c in matrices.items():
                gap = c.diagonal()[None, :] + c.diagonal()[:, None] - 2. * c
                check(np.isclose(gap.sum() / (width * (width - 1)), 2. * tau2), 'Noise mismatch')
                g = direction(frozen['Weight'][a:b], grades, c, arm, row)
                check(np.isfinite(g).all() and abs(g.sum()) < 1.e-9, 'Invalid initial gradient')
        groups.append((a, b, grades, matrices))
    check(pairs == 34828, 'Preference drift')
    return groups, dict(pairs=pairs, fallback=fallback, tau2=tau2)


def learn(out, model, blocks, batches, rows, groups, v, cut, offset, scale, frozen):
    docs, bias = cuda(v.toarray()), cuda(offset)
    params = list(blocks.parameters())

    def terms(q, j, arm, verify=False):
        a, b, grades, matrices = groups[j]
        key = cut(sparse.csr_matrix(q.detach().cpu().numpy()[None, :]))
        ids = torch.as_tensor(key.indices.astype(np.int64), device=q.device)
        check(len(ids) > 0, 'Empty fit support')
        scores = docs[a:b].index_select(1, ids) @ q[ids] / scale + bias[a:b]
        z = scores.detach().cpu().numpy().astype(float)
        if verify:
            check(np.allclose(z, frozen['Weight'][a:b], atol=3.e-6, rtol=1.e-5), 'Forward replay')
        g = direction(z, grades, matrices[arm], arm, j)
        check(np.isfinite(g).all(), 'Invalid adjoint')
        # A vector-Jacobian product; the scalar itself is NOT a loss estimate.
        return scores @ cuda(-g), float(np.linalg.norm(g))

    smoke = []
    for j, (idx, _, _) in enumerate(rows[:32]):
        q = forward(model, batches[idx // 16], 'query', 64)[0][idx % 16]
        value, norm = terms(q, j, 'Joint', True)
        g = torch.autograd.grad(value, params)
        smoke.append([norm, *(p.norm().item() for p in g)])
    check(np.isfinite(smoke).all() and np.min(np.max(smoke, axis=0)) > 0, 'No layer gradient')
    print('Verified first 32 lists and gradients', flush=True)
    trace = {}
    for arm in ARMS:
        with torch.no_grad():
            for p in params:
                p.zero_()
        sums = [np.zeros(tuple(p.shape), dtype=float) for p in params]
        steps = []
        for step, first in enumerate(range(0, len(rows), 4), 1):
            states, terms_batch, norms = {}, [], []
            blocks.zero_grad(set_to_none=True)
            for j in range(first, min(first + 4, len(rows))):
                batch, offset_in_batch = divmod(rows[j][0], 16)
                if batch not in states:
                    states[batch] = forward(model, batches[batch], 'query', 64)[0]
                term, norm = terms(states[batch][offset_in_batch], j, arm)
                terms_batch.append(term)
                norms.append(norm)
            torch.stack(terms_batch).mean().backward()
            del states, terms_batch, term
            steps.append(dict(score=norms, layer=[p.grad.norm().item() for p in params]))
            with torch.no_grad():
                for g, p, radius in zip(sums, params, RADII, strict=True):
                    g += p.grad.cpu().numpy()
                    value, _ = project(g, radius * step / 100., 'Free')
                    p.copy_(torch.from_numpy(value))
        check(len(steps) == 100, 'Schedule')
        trace[arm] = steps
        with (out / (arm + '-state.npz')).open('xb') as f:
            np.savez(f, *(p.detach().cpu().numpy() for p in params))
        print('Frozen', arm, flush=True)
    base.save(out / 'trace.json', dict(prefix=smoke, steps=trace))
    return {arm: digest(out / (arm + '-state.npz')) for arm in ARMS}


def run(out):
    cfg = base.setup()
    check(cfg['transformers'] == '5.3.0', 'Student environment')
    db, sha, sizes, keep, doc, q0, d0 = source()
    q0.sort_indices()
    d0.sort_indices()
    rows, _ = cohort(db, sizes, keep)
    folder = out.parent / 'd3501'
    record = previous(folder, sha)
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
    base.save(out / 'lock.json', dict(parent=PARENT, budget=sha, weight=WEIGHT, config=cfg, rows=rows,
                                     arms=ARMS, seed=SEED, draws=32, seeds=[23601, 24602], radii=RADII))
    c = read(BUDGET / 'receipt.json')['markets']['jp']['calibration']
    scale = db['scale']
    measured, work, empty, changes, table, impact = {}, {}, {}, {}, {}, {}
    zero = [np.zeros(tuple(p.shape), dtype=np.float32) for p in blocks.parameters()]
    for stage, mask, sel in [('fit', ~keep, ~doc), ('rest', keep, doc)]:
        y, n = db['grade'][sel], sizes[mask]
        bias = db['offset'][sel]
        frozen = panel(folder, record, stage, n, y)
        q, d = q0[mask], d0[sel]
        load(blocks, zero)
        check((encode(model, batches, mask) != q).nnz == 0, 'Frozen query replay')
        v, cut = pruning(q, d)
        anchor = cut(q)
        check(np.array_equal(local(anchor, v, n, scale, bias), frozen['Weight']), 'Baseline score drift')
        if stage == 'fit':
            groups, summary = geometry(frozen, anchor, v, bias, scale)
            locked = learn(out, model, blocks, batches, rows, groups, v, cut, bias, scale, frozen)
        lex = lexical(db['docs'], [db['qs'][i] for i in np.flatnonzero(mask)],
                      [db['docs'][i] for i in np.flatnonzero(sel)])
        lx = (lex[0] @ lex[1].tocsc().T).toarray() * (c['alpha'] / c['scale']['lexical'])
        stats, saved, impact[stage] = {}, dict(sizes=n, grade=y), {}
        for arm in (*CONTROL, *ARMS):
            if arm in CONTROL:
                own = frozen[arm]
                nd, strict = evaluate(own, y, n).T
                result = (frozen[arm + '_e'], nd, strict)
                stats[arm] = dict(ndcg=float(nd.mean()), strict=float(np.nanmean(strict)),
                                  known_e_100=float(np.nanmean(result[0])))
                ref = record['fit' if stage == 'fit' else 'stats'][arm]
                check(all(abs(ref[k] - val) < 1.e-12 for k, val in stats[arm].items()), 'Prior metric')
                if stage == 'rest' and arm != 'WeMM':
                    work[arm] = record['work'][arm]
                if stage == 'rest' and arm == 'Weight':
                    check(account(anchor, v, lex) == work[arm], 'Prior work')
            else:
                path = out / (arm + '-state.npz')
                check(digest(path) == locked[arm], 'Drift after training')
                with np.load(path, allow_pickle=False) as f:
                    load(blocks, [f['arr_0'], f['arr_1']])
                x = cut(encode(model, batches, mask))
                sparse.save_npz(out / (stage + '-' + arm + '.npz'), x, compressed=False)
                own = local(x, v, n, scale, bias)
                grid = (x @ v.tocsc().T).toarray().astype(float) / scale + lx
                stats[arm], result = score(grid, own, y, n)
                del grid
                if stage == 'rest':
                    work[arm] = account(x, v, lex)
                    empty[arm] = int((np.diff(x.indptr) == 0).sum())
                    same = x.sign().multiply(anchor.sign()).nnz
                    changes[arm] = dict(added=int(x.nnz - same), lost=int(anchor.nnz - same), overlap=int(same))
            saved[arm], saved[arm + '_e'] = own, result[0]
            impact[stage][arm] = accounting(frozen['Weight'], own, y, n)
            if stage == 'rest':
                table[arm] = result
        measured[stage] = stats
        with (out / (stage + '.npz')).open('xb') as f:
            np.savez(f, **saved)
        print('Scored', stage, flush=True)
    decision = decide(measured['fit'], table, impact['rest'], work, empty)
    return dict(**decision, fit=measured['fit'], stats=measured['rest'], summary=summary, work=work,
                empty=empty, changes=changes, parent=PARENT, budget=sha, impact=impact,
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
