"""L2.9b: joint two-sided margin distillation under hard human order."""

import argparse
from copy import deepcopy
from hashlib import sha256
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
from l2_angle_parent import controls, C_SHA, DENSE
from l2_angle_run import score
from l2_assignment_fit import artifacts
from l2_bank_train import encode
from l2_order import ARMS, plan, error
from l2_factor import turnover
import l2_factor_run as f
from l2_probe import attach
from l2_probe_run import read, SEED
from l2_role_run import prior, U_SHA
import l2_screen as base

SOURCE = 'b4f35eee9875e01499c53e9736cec661629abbcb26e0c30a8a63bb167b89d924'
W_SHA = '346d92fbb95810acbe66ea9f766295d70cec7bc855f40d6361a9c319143ddcec'


def source(rows, grade):
    p = base.ROOT / 'results/p902'
    for path, sha in [(p, SOURCE), (DENSE, W_SHA)]:
        check(digest(path / 'receipt.json') == read(path / 'done.json')['receipt'] == sha
              and not (path / 'failure.json').exists(), 'Teacher provenance')
    info = read(p / 'receipt.json')
    check(info['teacher'] == W_SHA and digest(p / 'scores.npz') == info['scores'], 'Teacher file')
    scale = read(DENSE / 'receipt.json')['calibration']['dense']
    check(len(rows) == 199 and max(b for _, _, b in rows) <= 25865 and scale > 0, 'Fit only')
    with np.load(p / 'scores.npz', allow_pickle=False) as data:
        return plan(rows, data['dense'] / scale, grade)


def train(model, tok, blocks, db, cache, values):
    opt = torch.optim.AdamW(blocks.parameters(), lr=f.LR, weight_decay=0., foreach=False)
    losses = []
    for start in range(0, len(db['rows']), 4):
        rows = db['rows'][start:start + 4]
        opt.zero_grad(set_to_none=True)
        for j, row in enumerate(rows, start):
            z = sum(score(model, tok, db, cache, row))
            t = torch.as_tensor(values[j] - values[j].mean(), dtype=z.dtype, device=z.device)
            loss = .5 * (z - z.mean() - t).square().mean()
            check(torch.isfinite(loss).item(), 'Nonfinite ranking loss')
            (loss / len(rows)).backward()
            losses.append([row[0], loss.item()])
        norm = torch.nn.utils.clip_grad_norm_(blocks.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if not start:
            first = sha256(b''.join(p.detach().cpu().numpy().tobytes()
                                    for p in blocks.parameters())).hexdigest()
        if start % 64 == 0:
            print(start, float(norm), losses[-1])
    return losses, first


def run(out):
    prior()
    _, _, fit = artifacts()
    db = f.prepare(out)
    arrays, expected = controls(read(out / 'lock.json'))
    ref = f.original_codes(db)
    check(len(db['rows']) == 199, 'Training roster')
    goals, support = source(db['rows'], db['grade'])
    print('Teacher support', support)
    english, _ = base.english()
    del english
    gc.collect()
    torch.cuda.empty_cache()
    model, tok = base.multilingual()
    db['lex'] = torch.as_tensor(db['offset'], device='cuda', dtype=torch.float32)
    torch.manual_seed(SEED)
    blocks = attach(model)
    params = sum(p.numel() for p in blocks.parameters() if p.requires_grad)
    check(params == 11264, 'Capacity')
    initial = deepcopy(blocks.state_dict())
    cache = {}

    @torch.no_grad()
    def predict(build=False):
        return np.concatenate([sum(score(model, tok, db, cache, row, build)).cpu().numpy()
                               for row in db['rows']])

    check(np.array_equal(predict(True), fit['zero']), 'FIT drift')
    _, first = f.train(model, tok, blocks, dict(db, rows=db['rows'][:4]), cache, 'C')
    check(first == expected, 'Shared update drift')
    blocks.load_state_dict(initial)
    where = out / 'zero'
    where.mkdir()
    encode(model, tok, db, cache, ref, where, 'zero', arrays['zero'])
    base.save(out / 'preflight.json', dict(
        control=C_SHA, previous=U_SHA, params=params, seed=SEED, shared=expected,
        teacher=SOURCE, support=support))
    print('Verified zero and original first update')
    manifests = {}
    for name in ARMS:
        blocks.load_state_dict(initial)
        print('Begin', name)
        path = out / name
        path.mkdir()
        losses, first = train(model, tok, blocks, db, cache, goals[name])
        base.save(path / 'train.json', dict(first=first, loss=losses))
        np.savez(path / 'weights.npz', **{k: v.cpu().numpy() for k, v in blocks.state_dict().items()})
        endpoint = predict()
        np.save(path / 'fit.npy', endpoint, allow_pickle=False)
        cuts = np.cumsum([len(t) for t in goals['Order']])[:-1]
        print(name, 'Order loss', error(np.split(endpoint, cuts), goals['Order']))
        item = encode(model, tok, db, cache, ref, path, name)
        for key, baseline in zip(('q', 'd'), ref, strict=True):
            item[key] = turnover(baseline, sparse.load_npz(path / (key + '.npz')), False)
        base.save(out / (name + '.json'), item)
        manifests[name] = digest(out / (name + '.json'))
        print('complete', name, item['ratios'])
    return dict(checks=digest(out / 'preflight.json'), files=manifests)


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
