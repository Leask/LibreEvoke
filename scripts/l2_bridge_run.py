"""L2.25a: train only on L2.21 A+B. No transfer computation here."""

import argparse
import fcntl
import gc
import os
import time
import traceback

import numpy as np
import torch

from l1_encode import check, digest
from l12_witness import idle
from l2_angle_parent import DENSE
from l2_bank import pick, validate
from l2_bank_eval import lexical
from l2_bank_run import W_SHA
from l2_bank_train import scores
from l2_bridge import anchors, ARMS, assess, margins, objective, targets
from l2_exposure_run import dense_input
from l2_groups_run import cohort
from l2_merge_run import source
from l2_probe_run import BUDGET, read, SEED
from l2_rank import RADII, attach, project
import l2_screen as base


def mine(out):
    db, sha, sizes, keep, doc, q, d = source()
    rows, origin = cohort(db, sizes, keep)
    db['rows'] = rows
    check(digest(DENSE / 'receipt.json') == W_SHA, 'Dense reference')
    (dq, dd), ref, dc = dense_input(sizes)
    cal = read(BUDGET / 'receipt.json')['markets']['jp']['calibration']
    titles = np.flatnonzero(~doc)
    queries = np.flatnonzero(~keep)
    own = db['grade'][titles]
    n = sizes[queries]
    masks = anchors(own, n)
    count = sum(int(own[b - length:b].max() == 3) for length, b in zip(n, n.cumsum(), strict=True))
    check(count >= 256 and len(queries) == 398 and len(titles) == 7055, 'Highest grade')
    lq, ld = lexical(db['docs'], [db['qs'][i] for i in queries], [db['docs'][j] for j in titles])
    lx = (lq @ ld.tocsc().T).toarray()
    sem = (q[queries] @ d[titles].tocsc().T).toarray().astype(float)
    dense = (dq[queries] @ dd[titles].T).astype(float)
    expected_lex = np.load(BUDGET / 'jp-lexical.npy', allow_pickle=False)[titles]
    mix = dense / dc['dense'] + dc['alpha'] * lx / dc['lexical']
    offset = cal['alpha'] * lx / cal['scale']['lexical']
    student = sem / db['scale'] + offset
    ids, local = [], []
    rng = np.random.default_rng(22501)
    for k, (length, b) in enumerate(zip(n, n.cumsum(), strict=True)):
        a = b - length
        check(np.allclose(dense[k, a:b], ref[titles[a:b]], rtol=1.e-5, atol=2.e-6)
              and np.allclose(lx[k, a:b], expected_lex[a:b], rtol=1.e-10, atol=1.e-10), 'On-list replay')
        selected, _, _ = pick(np.stack([lx[k], sem[k], dense[k]]), a, b, rng)
        ids.append(titles[selected])
        local.append(selected)
    ids, local = np.stack(ids), np.stack(local)
    validate(ids, rows, len(doc))
    check(not doc[ids].any(), 'Remainder item in training')
    # Verify the first block directly from the full FIT rows at stored precision.
    for j in range(32):
        i = queries[j]
        subset = ids[j]
        check(np.allclose((q[i] @ d[subset].T).toarray()[0], sem[j, local[j]], rtol=1.e-5, atol=2.e-6)
              and np.allclose(dq[i] @ dd[subset].T, dense[j, local[j]], rtol=1.e-5, atol=2.e-6),
              'Off-list replay')
    ix = np.arange(len(n))[:, None], local
    on = mix[np.repeat(np.arange(len(n)), n), np.arange(len(titles))]
    goal = margins(on, mix[ix], masks)
    bank = dict(ids=ids, target=mix[ix], offset=offset[ix], reference=student[ix], on=on, goal=goal)
    with (out / 'bank.npz').open('xb') as f:
        np.savez(f, **bank)
    return db, sha, origin, own, n, bank, count


def learn(blocks, predict, rows, labels, target, link):
    params = list(blocks.parameters())
    sums = [np.zeros(tuple(p.shape), dtype=float) for p in params]
    trace = []
    for step, start in enumerate(range(0, len(rows), 4), 1):
        batch = rows[start:start + 4]
        blocks.zero_grad(set_to_none=True)
        losses = []
        for j, (_, a, b) in enumerate(batch, start):
            own, off = predict(j)
            loss = objective(own, off, labels[a:b], target[j], None if link is None else link[j])
            check(torch.isfinite(loss).item(), 'Nonfinite objective')
            (loss / len(batch)).backward()
            losses.append(loss.item())
        norms = []
        with torch.no_grad():
            for p, g, radius in zip(params, sums, RADII, strict=True):
                g += p.grad.cpu().numpy()
                x, _ = project(g, radius * step / 100., 'Free')
                p.copy_(torch.as_tensor(x, dtype=p.dtype, device=p.device))
                norms.append(float(np.linalg.norm(x)))
        trace.append(dict(step=step, loss=losses, norms=norms))
        if step % 25 == 0:
            print('step', step, flush=True)
    check(len(trace) == 100 and np.allclose(norms, RADII), 'Schedule')
    return trace


def run(out):
    cfg = base.setup()
    db, sha, origin, grade, n, bank, count = mine(out)
    base.save(out / 'lock.json', dict(config=cfg, budget=sha, dense=W_SHA, rows=db['rows'], seed=SEED,
                                     mine=22501, shuffle=22502, bank=digest(out / 'bank.npz'), with_e=count,
                                     arms=ARMS, radii=RADII))
    print('Mined', len(n), count, flush=True)
    english, _ = base.english()
    del english
    gc.collect()
    torch.cuda.empty_cache()
    model, tok = base.multilingual()
    torch.manual_seed(SEED)
    blocks = attach(model)
    cache = {}

    def cuda(x):
        return torch.as_tensor(x, dtype=torch.float32, device='cuda')

    db['lex'] = cuda(db['offset'])
    bank['lex'] = cuda(bank['offset'])
    target = cuda(bank['target'])
    labels = torch.as_tensor(db['grade'], device='cuda')

    def predict(j, build=False):
        return scores(model, tok, db, cache, bank, j, build)

    @torch.no_grad()
    def reset():
        for p in blocks.parameters():
            p.zero_()

    @torch.no_grad()
    def measure(build=False):
        s = [predict(j, build) for j in range(len(n))]
        return torch.cat([v[0] for v in s]).cpu().numpy(), torch.stack([v[1] for v in s]).cpu().numpy()

    reset()
    data = dict(zero=measure(True))
    check(np.array_equal(data['zero'][0], origin), 'Frozen training replay')
    z0 = margins(*data['zero'], anchors(grade, n))
    drift = np.abs(data['zero'][1] - bank['reference'])
    goal = bank['goal']
    planned, perm = targets(z0, goal)
    check(np.count_nonzero(np.abs(goal - z0) > 1.e-4) >= 256, 'Weak support')
    print('Verified', len(perm), 'drift', drift.max(), flush=True)
    files = {}
    for arm in ARMS:
        reset()
        link = cuda(planned[arm]) if arm in planned else None
        trace = learn(blocks, predict, db['rows'], labels, target, link)
        data[arm] = measure()
        p = out / (arm + '-trace.json')
        base.save(p, dict(steps=trace))
        files[p.name] = digest(p)
        p = out / (arm + '-weights.npz')
        with p.open('xb') as f:
            np.savez(f, *[a.detach().cpu().numpy() for a in blocks.parameters()])
        files[p.name] = digest(p)
        print('Trained', arm, flush=True)
    arrays = {key + name: z for key, pair in data.items() for name, z in zip(('_on', '_off'), pair, strict=True)}
    p = out / 'scores.npz'
    with p.open('xb') as f:
        np.savez(f, grade=grade, sizes=n, perm=perm, **arrays)
    files[p.name] = digest(p)
    return dict(**assess(data, grade, n, goal), drift=float(drift.max()), residual_sd=float(np.std(goal - z0)),
                budget=sha, dense=W_SHA, files=files, with_e=count,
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
