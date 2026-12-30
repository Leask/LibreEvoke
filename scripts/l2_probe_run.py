"""Run paired JP TRAIN replay and gradient audit only after b01 passes."""

import argparse
import fcntl
import gc
import json
import os
import time
import traceback

import numpy as np
from scipy import sparse
import torch

from l1_encode import check, digest
from l11_metrics import cut
from l12_witness import idle
import l2_screen as base
from l2_budget import gates
from l2_probe import attach, derivatives, forward, gradient_summary, objectives

BUDGET = base.ROOT / 'results/b01'
SOURCE = base.ROOT / 'results/r3/2048'
LOCK = 'a511a4a3bd40c81b9e44062eafdd69a1052661dc44443ae5fc1fe06785a0c782'
SEED = 22021


def read(p):
    return json.loads(p.read_text())


def parent():
    check(not (BUDGET / 'failure.json').exists(), 'Parent failure')
    done = read(BUDGET / 'done.json')
    check(done['receipt'] == digest(BUDGET / 'receipt.json'), 'Parent receipt')
    receipt = read(BUDGET / 'receipt.json')
    check(receipt['lock'] == digest(BUDGET / 'lock.json') == LOCK, 'Parent lock')
    lock = read(BUDGET / 'lock.json')
    check(lock['parent'] == digest(SOURCE / 'receipt.json'), 'Teacher receipt')
    check(read(SOURCE / 'receipt.json')['markets']['jp']['sha'] ==
          digest(SOURCE / 'jp.npz'), 'Teacher rows')
    check(receipt['codes'] == digest(BUDGET / 'codes.json'), 'Code list')
    for name, sha in read(BUDGET / 'codes.json').items():
        check(digest(BUDGET / name) == sha, name)
    for k, value in receipt['markets'].items():
        check(value['lexical'] == digest(BUDGET / (k + '-lexical.npy')), k)
    jp = receipt['markets']['jp']
    flags = gates('jp', jp['fit'], jp['dev'])
    check(jp['pilot'] and jp['gates'] == flags and all(flags.values()), 'Pilot denied')
    return done['receipt'], jp, lock['config']


def paired(model, tok, texts, role, cap):
    batch = base.tokens(model, tok, texts, role)
    dynamic, support, _ = forward(model, batch, role, cap)
    fixed, _, zeros = forward(model, batch, role, cap, support)
    check(not zeros.item() and torch.equal(dynamic, fixed), 'Unequal paired zero')
    return dict(dynamic=dynamic, fixed=fixed)


@torch.no_grad()
def replay(model, tok, texts, role, cap):
    p = BUDGET / ('jp-multi-' + role[0] + '.npz')
    target = cut(sparse.load_npz(p)[:len(texts)], cap)
    drift = {}
    for size in (16, 8):
        mismatch = turnover = 0
        peak = 0.
        for i in range(0, len(texts), size):
            part = texts[i:i + size]
            result = paired(model, tok, part, role, cap)['dynamic'].cpu().numpy()
            expected = target[i:i + size].toarray()
            mismatch += int((expected != result).any(axis=1).sum())
            turnover += int(((expected > 0) != (result > 0)).sum())
            peak = max(peak, float(np.abs(expected - result).max()))
        drift[str(size)] = dict(rows=len(texts), changed=mismatch,
                                symmetric_difference=turnover, peak=peak)
        print(role, size, drift[str(size)])
        check(size != 16 or not mismatch, 'Cached replay drift')
    return drift


def gradients(model, tok, params, query, titles, grade, teacher, lex, info):
    q = paired(model, tok, [query], 'query', 64)
    docs = [paired(model, tok, titles[i:i + 16], 'document', info['cap'])
            for i in range(0, len(titles), 16)]
    scale = info['calibration']['scale']
    offset = info['calibration']['alpha'] * lex / scale['lexical']
    grads = {}
    for arm, row in q.items():
        vectors = torch.cat([x[arm] for x in docs])
        score = (row @ vectors.T).flatten() / scale['matched'] + offset
        losses = objectives(score, grade, teacher)
        grads[arm] = {k: derivatives(row, vectors, loss, params)
                      for k, loss in losses.items()}
    return grads


def audit(out):
    sha, info, old = parent()
    cfg = base.setup()
    for name, value in old.items():
        if name != 'code':
            check(cfg[name] == value, name)
    for name in ('l2_screen.py', 'l2_budget.py', 'l2_metrics.py'):
        check(old['code'][name] == cfg['code'][name], name)
    base.save(out / 'lock.json', dict(parent=sha, config=cfg, seed=SEED, cap=info['cap']))
    qs, docs, lengths, labels = base.panel('jp', 32, cfg)
    with np.load(SOURCE / 'jp.npz', allow_pickle=False) as z:
        check(np.array_equal(z['grade'][:len(labels)], labels)
              and np.array_equal(z['length'][:len(qs)], lengths), 'Misaligned teacher')
        teacher = torch.tensor(z['teacher'][:len(labels)], device='cuda')
    y = torch.tensor(labels, device='cuda')
    lex = torch.tensor(np.load(BUDGET / 'jp-lexical.npy', allow_pickle=False)[:len(labels)],
                       device='cuda', dtype=torch.float32)
    # Register the local, checksum-verified modeling class used by both checkpoints.
    english, _ = base.english()
    del english
    gc.collect()
    torch.cuda.empty_cache()
    model, tok = base.multilingual()
    torch.manual_seed(SEED)
    blocks = attach(model)
    params = [block.up.weight for block in blocks]
    drift = dict(query=replay(model, tok, qs, 'query', 64),
                 document=replay(model, tok, docs, 'document', info['cap']))
    base.save(out / 'replay.json', drift)
    samples = []
    begin = 0
    for i, n in enumerate(lengths[:8]):
        s = slice(begin, begin + int(n))
        samples.append(gradients(model, tok, params, qs[i], docs[s], y[s],
                                 teacher[s], lex[s], info))
        begin = s.stop
        print('paired gradients', i + 1)
    summary = gradient_summary(samples)
    passed = all(v[key]['lists'] >= 4 and v[key]['norm'] > 0
                 for arm in summary.values() for v in arm.values()
                 for key in ('human', 'within'))
    check(all(not p.count_nonzero().item() for p in params), 'Unexpected update')
    return dict(gradient=summary, drift=drift, passed=passed, updates=0,
                count=sum(p.numel() for p in blocks.parameters()))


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
        values = audit(out)
        base.save(out / 'receipt.json', dict(
            **values, lock=digest(out / 'lock.json'), elapsed=time.monotonic() - start,
            peak_bytes=torch.cuda.max_memory_allocated()))
        base.save(out / 'done.json', dict(receipt=digest(out / 'receipt.json')))
    except BaseException:
        base.save(out / 'failure.json', dict(trace=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
