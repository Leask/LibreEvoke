"""L2.7b: graded assignment on complete lists, no quota or inference change."""

import argparse
from copy import deepcopy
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
from l12_witness import idle
from l2_angle_parent import controls, C_SHA
from l2_bank_train import encode
from l2_factor import turnover
import l2_factor_run as f
from l2_probe import attach
from l2_probe_run import read, SEED
import l2_assignment as rank
from l2_role_run import prior, U_SHA
import l2_screen as base


def sample(model, tok, db, cache, row, arm, build=False):
    i, a, b = row
    q, d, count = f.pair(model, tok, db, db['qs'][i:i + 1], db['docs'][a:b],
                         cache.setdefault(i, {}), build, False)
    check(not count, 'Unexpected censoring')
    z = (q @ d.T).flatten() / db['scale'] + db['lex'][a:b]
    return rank.objective(z, db['grade'][a:b], arm)


def train(model, tok, blocks, db, cache, arm):
    opt = torch.optim.AdamW(blocks.parameters(), lr=f.LR, weight_decay=0., foreach=False)
    stats, losses = [], []
    for start in range(0, len(db['rows']), 4):
        rows = db['rows'][start:start + 4]
        opt.zero_grad(set_to_none=True)
        for row in rows:
            loss, signal = sample(model, tok, db, cache, row, arm)
            (loss / len(rows)).backward()
            stats.append(signal)
            losses.append([row[0], loss.item()])
        norm = torch.nn.utils.clip_grad_norm_(blocks.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if not start:
            first = sha256(b''.join(p.detach().cpu().numpy().tobytes()
                                    for p in blocks.parameters())).hexdigest()
        if start % 64 == 0:
            print(arm, start, float(norm), losses[-1])
    return dict(first=first, loss=losses, signal=stats)


def run(out):
    prior()
    db = f.prepare(out)
    arrays, expected = controls(read(out / 'lock.json'))
    ref = f.original_codes(db)
    check(len(db['rows']) == 199, 'Training roster')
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
    db['lex'] = torch.as_tensor(db['offset'], device='cuda', dtype=torch.float32)
    cache = {}
    with torch.no_grad():
        screen = [sample(model, tok, db, cache, row, 'Head', True)[1] for row in db['rows']]
    summary = rank.summarize(screen)
    print('Screen', summary)
    _, first = f.train(model, tok, blocks, dict(db, rows=db['rows'][:4]), cache, 'C')
    check(first == expected, 'Shared update drift')
    blocks.load_state_dict(initial)
    where = out / 'zero'
    where.mkdir()
    encode(model, tok, db, cache, ref, where, 'zero', arrays['zero'])
    base.save(out / 'preflight.json', dict(
        control=C_SHA, previous=U_SHA, params=params, seed=SEED,
        shared=expected, trace=screen, screen=summary))
    print('Verified zero and original first update')
    manifests = {}
    if summary['eligible']:
        for name in rank.ARMS:
            blocks.load_state_dict(initial)
            path = out / name
            path.mkdir()
            trace = train(model, tok, blocks, db, cache, name)
            print(name, rank.summarize(trace['signal']))
            base.save(path / 'train.json', trace)
            np.savez(path / 'weights.npz', **{k: v.detach().cpu().numpy() for k, v in blocks.state_dict().items()})
            item = encode(model, tok, db, cache, ref, path, name)
            for key, baseline in zip(('q', 'd'), ref, strict=True):
                item[key] = turnover(baseline, sparse.load_npz(path / (key + '.npz')), False)
            base.save(out / (name + '.json'), item)
            manifests[name] = digest(out / (name + '.json'))
            print('complete', name, item['ratios'])
    return dict(checks=digest(out / 'preflight.json'), files=manifests, screen=summary)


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
