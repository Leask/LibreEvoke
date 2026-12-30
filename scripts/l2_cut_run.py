"""L2.5a: exact c01 human forward, query-exchange gradient only."""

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
import l2_cut as cut
from l2_role_run import prior, U_SHA
import l2_screen as base


def sample(model, tok, db, cache, row, keys, arm, build=False):
    i, a, b = row
    if build:
        hard, d, count = f.pair(model, tok, db, db['qs'][i:i + 1], db['docs'][a:b],
                                cache.setdefault(i, {}), True, False)
    # Preserve the query-before-document graph order of the shared adapters.
    wide, _, c = f.forward(model, cache[i]['q'][0][0], 'query', cut.K + cut.BAND)
    if not build:
        d, count = f.batches(model, tok, db['docs'][a:b], 'document', db['cap'],
                             cache[i]['d'], False, False)
    check(not count and not c.item(), 'Unexpected censoring')
    q, loss, stats = cut.objective(wide, d, db['scale'], db['lex'][a:b],
                                   db['labels'][a:b], keys, arm)
    check(torch.isfinite(loss).item(), 'Nonfinite loss')
    if build:
        check(torch.equal(hard, q) and torch.equal(hard @ d.T, q @ d.T), 'Hard score drift')
    return loss, stats


def train(model, tok, blocks, db, cache, keys, arm):
    opt = torch.optim.AdamW(blocks.parameters(), lr=f.LR, weight_decay=0., foreach=False)
    stats, losses = [], []
    for start in range(0, len(db['rows']), 4):
        rows = db['rows'][start:start + 4]
        opt.zero_grad(set_to_none=True)
        for j, row in enumerate(rows, start):
            loss, signal = sample(model, tok, db, cache, row, keys[j], arm)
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
    keys = cut.plan()
    check(len(db['rows']) == len(keys), 'Training roster')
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
    db['labels'] = torch.as_tensor(db['grade'], device='cuda')
    db['lex'] = torch.as_tensor(db['offset'], device='cuda', dtype=torch.float32)
    cache = {}
    with torch.no_grad():
        screen = [sample(model, tok, db, cache, row, key, 'Exchange', True)[1]
                  for row, key in zip(db['rows'], keys, strict=True)]
    summary = cut.summarize(screen)
    print('Screen', summary)
    snapshot = train(model, tok, blocks, dict(db, rows=db['rows'][:4]), cache, keys, 'C')
    check(snapshot['first'] == expected, 'First shared update drift')
    blocks.load_state_dict(initial)
    where = out / 'zero'
    where.mkdir()
    encode(model, tok, db, cache, ref, where, 'zero', arrays['zero'])
    base.save(out / 'preflight.json', dict(
        control=C_SHA, previous=U_SHA, params=params, seed=cut.SEED,
        plan=sha256(keys.tobytes()).hexdigest(), shared=expected, trace=screen, screen=summary))
    print('Verified zero and original first update')
    manifests = {}
    if summary['eligible']:
        for name in cut.ARMS:
            blocks.load_state_dict(initial)
            path = out / name
            path.mkdir()
            trace = train(model, tok, blocks, db, cache, keys, name)
            print(name, cut.summarize(trace['signal']))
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
