"""L2.8a: change only the row space of the two zero-output adapters."""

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
from torch.nn import functional as F

from l1_encode import check, digest
from l12_witness import idle
from l2_angle_parent import controls, C_SHA
from l2_angle_run import score
from l2_assignment_fit import artifacts
from l2_bank_train import encode
from l2_basis import ARMS, factors, PERM_SEED, PILOT
from l2_factor import turnover
import l2_factor_run as f
from l2_probe import attach
from l2_probe_run import read, SEED
from l2_role_run import prior, U_SHA
import l2_screen as base


def residual(w):
    def hook(module, args, output):
        with torch.autocast(output.device.type, enabled=False):
            return output + F.linear(args[0].float(), w).to(output.dtype)
    return hook


def pilot(model, tok, db, zero):
    model.requires_grad_(False)
    layers = [model.backbone.layers[-1].mlp.Wo, model.head.lift]
    weights = [torch.zeros_like(layer.weight, dtype=torch.float32, requires_grad=True) for layer in layers]
    hooks = [layer.register_forward_hook(residual(w)) for layer, w in zip(layers, weights, strict=True)]
    pos = 0
    try:
        for row in db['rows'][:PILOT]:
            _, a, b = row
            z = sum(score(model, tok, db, {}, row, True))
            check(np.array_equal(z.detach().cpu().numpy(), zero[pos:pos + b - a]), 'Pilot drift')
            pos += b - a
            y = torch.as_tensor(db['grade'][a:b], device=z.device)
            hi, lo = torch.where(y[:, None] > y)
            (F.softplus(z[lo] - z[hi]).mean() / PILOT).backward()
        return [w.grad.cpu().numpy() for w in weights]
    finally:
        for hook in hooks:
            hook.remove()


def run(out):
    prior()
    _, _, fit = artifacts()
    db = f.prepare(out)
    arrays, expected = controls(read(out / 'lock.json'))
    ref = f.original_codes(db)
    check(len(db['rows']) == 199, 'Training roster')
    english, _ = base.english()
    del english
    gc.collect()
    torch.cuda.empty_cache()
    model, tok = base.multilingual()
    db['lex'] = torch.as_tensor(db['offset'], device='cuda', dtype=torch.float32)
    grads = pilot(model, tok, db, fit['zero'])
    torch.manual_seed(SEED)
    blocks = attach(model)
    params = sum(p.numel() for p in blocks.parameters() if p.requires_grad)
    check(params == 11264, 'Capacity')
    initial = deepcopy(blocks.state_dict())
    rng = np.random.default_rng(PERM_SEED)
    evidence, probes = {}, []
    for i, (block, grad) in enumerate(zip(blocks, grads, strict=True)):
        a = block.down.weight.detach().cpu().numpy()
        check(not torch.count_nonzero(block.up.weight), 'Nonzero adapter')
        plans, summary = factors(grad, a, rng)
        probes.append(summary)
        evidence.update({f'{key}{i}': val for key, val in dict(plans, grad=grad, init=a.copy()).items()})
    print('Pilot', probes)
    np.savez(out / 'basis.npz', **evidence)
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
        basis=digest(out / 'basis.npz'), probes=probes))
    print('Verified zero and original first update')
    manifests = {}
    for name in ARMS:
        blocks.load_state_dict(initial)
        with torch.no_grad():
            for i, block in enumerate(blocks):
                block.down.weight.copy_(torch.from_numpy(evidence[name + str(i)]))
        check(np.array_equal(predict(), fit['zero']), 'Changed starting scores')
        path = out / name
        path.mkdir()
        losses, first = f.train(model, tok, blocks, db, cache, 'C')
        base.save(path / 'train.json', dict(first=first, loss=losses))
        np.savez(path / 'weights.npz', **{k: v.cpu().numpy() for k, v in blocks.state_dict().items()})
        np.save(path / 'fit.npy', predict(), allow_pickle=False)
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
