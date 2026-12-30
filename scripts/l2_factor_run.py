"""Run all arms of the L2.2c JP TRAIN pilot in an isolated workspace."""

import argparse
from copy import deepcopy
from dataclasses import replace
import fcntl
import gc
from hashlib import sha256
import os
import time
import traceback

import numpy as np
from scipy import sparse
import torch

from l1_encode import check, digest
from l11_metrics import cut
from l12_witness import idle
from l2_budget import cost
from l2_factor import ARMS, plan, summarize, turnover
from l2_metrics import describe, evaluate as metrics
from l2_probe import attach, forward, objectives
from l2_probe_run import BUDGET, SOURCE, SEED, parent, read
import l2_screen as base

PROBE = base.ROOT / 'results/p01'
PARENT = '480e4c65a6e704dace8baf142427ab4b7a98c307248ca6efc4fb89c162cc3b43'
FIT = 256
DEV = 1536
LR = .0002


def prepare(out):
    sha, info, _ = parent()
    check(read(PROBE / 'done.json')['receipt'] == digest(PROBE / 'receipt.json')
          == PARENT, 'Probe provenance')
    pre = read(PROBE / 'receipt.json')
    check(pre['passed'] and pre['updates'] == 0
          and digest(PROBE / 'lock.json') == pre['lock'], 'Ineligible pilot')
    lock = read(PROBE / 'lock.json')
    check(lock['parent'] == sha and lock['cap'] == info['cap'] == 348, 'Calibration')
    cfg = base.setup()
    for k, v in lock['config'].items():
        if k == 'code':
            for path, value in v.items():
                if path.endswith('.py') and not path.startswith('test_'):
                    check(cfg[k][path] == value, path)
        else:
            check(cfg[k] == v, k)
    qs, docs, lengths, y = base.panel('jp', 2048, cfg)
    with np.load(SOURCE / 'jp.npz', allow_pickle=False) as data:
        check(np.array_equal(data['grade'], y) and
              np.array_equal(data['length'], lengths), 'Teacher alignment')
        stop = int(lengths[:FIT].sum())
        teacher = data['teacher'][:stop]
    rows, shuffled = plan(y[:stop], teacher, lengths[:FIT], SEED + 1)
    lex = np.load(BUDGET / 'jp-lexical.npy', allow_pickle=False)
    spec = info['calibration']
    offset = spec['alpha'] * lex / spec['scale']['lexical']
    base.save(out / 'lock.json', dict(
        parent=PARENT, config=cfg, arms=ARMS, training_rows=rows,
        seed=SEED, shuffle=sha256(shuffled.tobytes()).hexdigest(),
        fit=FIT, dev=DEV, lr=LR, scale=spec, cap=info['cap']))
    return dict(qs=qs, docs=docs, lengths=lengths, grade=y, offset=offset, rows=rows,
                teacher=teacher, shuffle=shuffled, scale=spec['scale']['matched'],
                cap=info['cap'], expected=info['dev']['metrics']['matched_mix'])


def batches(model, tok, texts, role, cap, cache, build, fixed):
    chunks = []
    censored = 0
    for i in range(0, len(texts), 16):
        part = texts[i:i + 16]
        slot = i // 16
        if build:
            cache.append([base.tokens(model, tok, part, role), None])
        batch, support = cache[slot]
        x, ids, n = forward(model, batch, role, cap, support if fixed else None)
        if build:
            cache[slot][1] = replace(ids, posting_ids=ids.posting_ids.clone())
        chunks.append(x)
        censored += int(n.item())
    check(len(chunks) == len(cache), 'Batch plan')
    return torch.cat(chunks), censored


def pair(model, tok, db, qs, ds, cache, build, fixed):
    q, cq = batches(model, tok, qs, 'query', 64, cache.setdefault('q', []), build, fixed)
    d, cd = batches(model, tok, ds, 'document', db['cap'], cache.setdefault('d', []),
                    build, fixed)
    return q, d, cq + cd


def train(model, tok, blocks, db, cache, arm):
    kind, mode = ARMS[arm]
    fixed = kind == 'fixed'
    opt = torch.optim.AdamW(blocks.parameters(), lr=LR, weight_decay=0., foreach=False)
    labels = torch.as_tensor(db['grade'], device='cuda')
    teacher = torch.as_tensor(db['shuffle' if mode == 'shuffle' else 'teacher'],
                              device='cuda')
    offset = torch.as_tensor(db['offset'], device='cuda', dtype=torch.float32)
    losses = []
    first = None
    for start in range(0, len(db['rows']), 4):
        rows = db['rows'][start:start + 4]
        opt.zero_grad(set_to_none=True)
        for i, a, b in rows:
            qs, ds = db['qs'][i:i + 1], db['docs'][a:b]
            q, d, count = pair(model, tok, db, qs, ds, cache[i], False, fixed)
            score = (q @ d.T).flatten() / db['scale'] + offset[a:b]
            terms = objectives(score, labels[a:b], teacher[a:b])
            kd = terms.get('within', score.new_zeros(()))
            loss = terms['human'] if mode == 'human' else terms['human'] + kd
            check(torch.isfinite(loss).item(), 'Invalid loss')
            (loss / len(rows)).backward()
            losses.append([i, terms['human'].item(), kd.item(), count])
        norm = torch.nn.utils.clip_grad_norm_(blocks.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if not start:
            first = sha256(b''.join(p.detach().cpu().numpy().tobytes()
                                    for p in blocks.parameters())).hexdigest()
        if not start or start % 64 == 0:
            print(arm, start, float(norm), losses[-1])
    return losses, first


@torch.no_grad()
def evaluate(model, tok, db, cache, arm, original, out):
    build = arm == 'zero'
    fixed = not build and ARMS[arm][0] == 'fixed'
    qs, docs, count = [], [], 0
    start = int(db['lengths'][:DEV].sum())
    a = start
    for i in range(DEV, len(db['qs']), 32):
        b = a + int(db['lengths'][i:i + 32].sum())
        q, d, n = pair(model, tok, db, db['qs'][i:i + 32], db['docs'][a:b],
                       cache.setdefault(i, {}), build, fixed)
        count += n
        qs.append(sparse.csr_matrix(q.cpu().numpy()))
        docs.append(sparse.csr_matrix(d.cpu().numpy()))
        a = b
    q, d = [sparse.vstack(parts, format='csr') for parts in (qs, docs)]
    ref_q, ref_d = original
    if build:
        check((q != ref_q).nnz == (d != ref_d).nnz == 0, 'Evaluation zero drift')
    qstats, dstats = turnover(ref_q, q, fixed), turnover(ref_d, d, fixed)
    logits, _ = describe(q, d, db['lengths'][DEV:])
    mixed = logits / db['scale'] + db['offset'][start:]
    values = dict(semantic=logits, mixed=mixed)
    path = out / (arm + '.npz')
    with path.open('xb') as f:
        np.savez(f, **values)
    return values, dict(query=qstats, doc=dstats, scores=digest(path),
                        ratios=(cost(q, d) / cost(ref_q, ref_d)).tolist(),
                        censored=count / (q.nnz + d.nnz))


def original_codes(db):
    start = int(db['lengths'][:DEV].sum())
    q = sparse.load_npz(BUDGET / 'jp-multi-q.npz')[DEV:]
    d = sparse.load_npz(BUDGET / 'jp-multi-d.npz')[start:]
    return q, cut(d, db['cap'])


def run(out):
    db = prepare(out)
    english, _ = base.english()
    del english
    gc.collect()
    torch.cuda.empty_cache()
    model, tok = base.multilingual()
    torch.manual_seed(SEED)
    blocks = attach(model)
    initial = deepcopy(blocks.state_dict())
    original = original_codes(db)
    cache, arrays, stats = {}, {}, {}
    arrays['zero'], stats['zero'] = evaluate(model, tok, db, cache, 'zero', original, out)
    n = int(db['lengths'][:DEV].sum())
    baseline = metrics(arrays['zero']['mixed'], db['grade'][n:], db['lengths'][DEV:])
    check(np.allclose(np.nanmean(baseline, axis=0), db['expected'],
                      rtol=0, atol=1.e-12), 'Pre-training metric mismatch')
    base.save(out / 'zero.json', stats['zero'])
    print('Verified paired evaluation zero')
    with torch.no_grad():
        for i, a, b in db['rows']:
            pair(model, tok, db, db['qs'][i:i + 1], db['docs'][a:b],
                 cache.setdefault(i, {}), True, False)
    print('Training lists', len(db['rows']))
    first = {}
    for arm, (_, mode) in ARMS.items():
        start = time.monotonic()
        blocks.load_state_dict(initial)
        losses, checksum = train(model, tok, blocks, db, cache, arm)
        check(first.setdefault(mode, checksum) == checksum, 'First update drift')
        path = out / (arm + '-weights.npz')
        with path.open('xb') as f:
            np.savez(f, **{k: v.detach().cpu().numpy() for k, v in blocks.state_dict().items()})
        arrays[arm], stats[arm] = evaluate(model, tok, db, cache, arm, original, out)
        stats[arm].update(first=checksum, weights=digest(path),
                          elapsed=time.monotonic() - start)
        base.save(out / (arm + '.json'), dict(stats=stats[arm], losses=losses))
        print(arm, 'complete', stats[arm]['elapsed'], stats[arm]['ratios'])
    n = int(db['lengths'][:DEV].sum())
    results = summarize(arrays, db['grade'][n:], db['lengths'][DEV:], stats)
    check(np.allclose(results['metrics']['zero']['mixed'], db['expected'],
                      rtol=0, atol=1.e-12), 'Paired metric mismatch')
    return dict(**results, stats=stats, first=first)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    args = parser.parse_args()
    check(args.run.isalnum() and os.environ.get('CUDA_VISIBLE_DEVICES') == '0',
          'Run name or GPU')
    guard = (base.ROOT / 'gpu0.lock').open('a')
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    start = time.monotonic()
    out = base.ROOT / 'results' / args.run
    out.mkdir()
    try:
        idle()
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        values = run(out)
        base.save(out / 'receipt.json', dict(
            **values, lock=digest(out / 'lock.json'), elapsed=time.monotonic() - start,
            peak_bytes=torch.cuda.max_memory_allocated()))
        base.save(out / 'done.json', dict(receipt=digest(out / 'receipt.json')))
    except BaseException:
        base.save(out / 'failure.json', dict(trace=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
