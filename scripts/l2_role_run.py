"""L2.4b intervention using the unchanged c01 human training loop."""

import argparse
from copy import deepcopy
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
from l2_angle_parent import controls, C_SHA
from l2_bank_train import encode
from l2_factor import turnover
import l2_factor_run as f
from l2_probe import attach
from l2_probe_run import read, SEED
from l2_role import ARMS, ROUTING_SEED, Router, signs
import l2_screen as base

PREVIOUS = base.ROOT / 'results/u01'
U_SHA = 'bf70f106fe819302c22b0cb9f56c75c43051fbea3516eb4ab111b935ebacebcc'


def prior():
    check(not (PREVIOUS / 'failure.json').exists()
          and read(PREVIOUS / 'done.json')['receipt'] == digest(PREVIOUS / 'receipt.json') == U_SHA,
          'u01 not complete')
    old = read(PREVIOUS / 'receipt.json')
    check(digest(PREVIOUS / 'C.json') == old['files']['C.json'], 'C manifest')
    for file, expected in read(PREVIOUS / 'C.json')['files'].items():
        check(digest(PREVIOUS / 'C' / file) == expected, 'Recovered C file')


def batches(db, model, tok, router, plan):
    result = {}
    q, d = plan

    def pack(text, role, control):
        cache = []
        for i in range(0, len(text), 16):
            batch = base.tokens(model, tok, text[i:i + 16], role)
            router.bind(batch, role, control[i:i + 16])
            cache.append([batch, None])
        return cache

    def bind(i, j, a, b):
        result[i] = dict(q=pack(db['qs'][i:j], 'query', q[i:j]),
                         d=pack(db['docs'][a:b], 'document', d[a:b]))

    for i, a, b in db['rows']:
        bind(i, i + 1, a, b)
    off = int(db['lengths'][:f.DEV].sum())
    for i in range(f.DEV, len(q), 32):
        end = off + int(db['lengths'][i:i + 32].sum())
        bind(i, i + 32, off, end)
        off = end
    check(off == len(d), 'Total title coverage')
    return result


@torch.no_grad()
def verify_zero(model, tok, db, cache, ref):
    start = int(db['lengths'][:f.DEV].sum())
    a = start
    for i in range(f.DEV, len(db['qs']), 32):
        b = a + int(db['lengths'][i:i + 32].sum())
        q, d, censored = f.pair(model, tok, db, db['qs'][i:i + 32], db['docs'][a:b],
                                cache[i], False, False)
        for tensor, original in ((q, ref[0][i - f.DEV:i - f.DEV + 32]),
                                 (d, ref[1][a - start:b - start])):
            check(np.array_equal(tensor.cpu().numpy(), original.toarray()), 'Routed zero drift')
        check(censored == 0, 'Unexpected truncation')
        a = b


def run(out):
    prior()
    db = f.prepare(out)
    _, expected = controls(read(out / 'lock.json'))
    plan = signs(db['lengths'], db['rows'], f.DEV)
    with (out / 'plan.npz').open('xb') as stream:
        np.savez(stream, q=plan[0], d=plan[1])
    ref = f.original_codes(db)
    english, _ = base.english()
    del english
    gc.collect()
    torch.cuda.empty_cache()
    model, tok = base.multilingual()
    torch.manual_seed(SEED)
    blocks = attach(model)
    params = sum(p.numel() for p in blocks.parameters() if p.requires_grad)
    check(params == 11264, 'Capacity')
    initial = deepcopy(blocks.state_dict())
    router = Router(model, blocks)
    cache = batches(db, model, tok, router, plan)
    for name in ARMS:
        router.arm = name
        verify_zero(model, tok, db, cache, ref)
        router.finish()
        print('zero', name, router.calls)

    router.arm = 'Shared'
    _, replay = f.train(model, tok, blocks, dict(db, rows=db['rows'][:4]), cache, 'C')
    router.finish()
    check(replay == expected, 'First shared update drift')
    summary = dict(control=C_SHA, previous=U_SHA, params=params, seed=ROUTING_SEED,
                   plan=digest(out / 'plan.npz'), shared=replay)
    base.save(out / 'preflight.json', summary)
    print('Verified both routed zeros and shared first update')
    manifests = {}
    for name in ARMS:
        router.arm = name
        blocks.load_state_dict(initial)
        path = out / name
        path.mkdir()
        trace, first = f.train(model, tok, blocks, db, cache, 'C')
        router.finish()
        check(first != expected and len(trace) == 199 and all(item[3] == 0 for item in trace),
              'Inactive contrast or missing row')
        base.save(path / 'train.json', dict(first=first, loss=[v[:2] for v in trace]))
        np.savez(path / 'weights.npz', **{k: v.detach().cpu().numpy() for k, v in blocks.state_dict().items()})
        item = encode(model, tok, db, cache, ref, path, name)
        router.finish()
        for key, baseline in zip(('q', 'd'), ref, strict=True):
            item[key] = turnover(baseline, sparse.load_npz(path / (key + '.npz')), False)
        base.save(out / (name + '.json'), item)
        manifests[name] = digest(out / (name + '.json'))
        print('complete', name, item['ratios'])
    router.close()
    return dict(checks=digest(out / 'preflight.json'), files=manifests, calls=router.calls)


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
