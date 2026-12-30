"""L2.8b: pre-update directional derivatives, no optimization or DEV inference."""

import argparse
import fcntl
import gc
import os
import time
import traceback

import numpy as np
import torch
from torch.nn import functional as F

from l1_encode import check, digest
from l12_witness import idle
from l2_angle_parent import controls
from l2_angle_run import score
from l2_assignment_fit import artifacts
from l2_basis import PERM_SEED, PILOT
from l2_basis_run import residual
import l2_factor_run as f
from l2_probe_run import read
from l2_relative import KEYS, relative, summary
import l2_screen as base

S801 = '173566b7ae732b63125f77b8264be530f32da0cbaa9c44d9eb6ae6afb025ef04'


def reference():
    p = base.ROOT / 'results/s801'
    check(digest(p / 'receipt.json') == S801 == read(p / 'done.json')['receipt']
          and not (p / 'failure.json').exists(), 'Pilot receipt')
    check(read(p / 'receipt.json')['checks'] == digest(p / 'preflight.json')
          and digest(p / 'basis.npz') == read(p / 'preflight.json')['basis'], 'Pilot matrix')
    with np.load(p / 'basis.npz', allow_pickle=False) as data:
        return [data['grad' + str(i)] for i in range(2)]


def unit(x):
    return x / torch.linalg.vector_norm(x).clamp_min(1.e-24)


def pack(raw, rev, shape, rng, old):
    check(np.array_equal(raw.cpu().numpy(), old), 'Pilot gradient drift')
    x, y, z = [v.double() for v in (raw, rev, shape)]
    null = z[:, torch.as_tensor(rng.permutation(z.shape[1]), device=z.device)]
    mats = [x, y, .5 * (x + y), .5 * (x - y), z, null]
    basis = torch.stack([unit(a.flatten()) for a in mats])
    norms = {k: float(torch.linalg.vector_norm(v)) for k, v in zip(KEYS, mats, strict=True)}
    return basis, dict(norms=norms, gram=(basis @ basis.T).cpu().tolist())


def trace(model, tok, db, fit, weights, old):
    accum = [[torch.zeros_like(w) for w in weights] for _ in range(3)]
    pos, zeros, data = 0, 0, []
    for j, row in enumerate(db['rows']):
        _, a, b = row
        z = sum(score(model, tok, db, {}, row, True))
        values = z.detach().cpu().numpy()
        check(np.array_equal(values, fit[pos:pos + b - a]), 'Zero score')
        pos += b - a
        grade = db['grade'][a:b]
        v = relative(values, grade)
        g = torch.as_tensor(v, device=z.device, dtype=z.dtype)
        if j < PILOT:
            y = torch.as_tensor(grade, device=z.device)
            hi, lo = torch.where(y[:, None] > y)
            gap = z[lo] - z[hi]
            losses = [F.softplus(gap).mean(), F.softplus(-gap).mean(), z @ g]
            for k, loss in enumerate(losses):
                grads = torch.autograd.grad(loss / PILOT, weights, retain_graph=k < 2)
                for target, grad in zip(accum[k], grads, strict=True):
                    target.add_(grad)
            if j == PILOT - 1:
                rng = np.random.default_rng(PERM_SEED)
                basis, info = zip(*(pack(*triple, rng, ref) for triple, ref in
                                    zip(zip(*accum, strict=True), old, strict=True)))
                print('Verified pilot')
            continue
        zeros += int(not np.any(v))
        grads = torch.autograd.grad(z @ g, weights)
        data.append(torch.stack([m @ unit(t.double().flatten())
                                 for m, t in zip(basis, grads, strict=True)]))
    check(pos == len(fit), 'Panel coverage')
    return torch.stack(data).cpu().numpy(), info, zeros


def run(out):
    _, _, fit = artifacts()
    db = f.prepare(out)
    controls(read(out / 'lock.json'))
    old = reference()
    english, _ = base.english()
    del english
    gc.collect()
    torch.cuda.empty_cache()
    model, tok = base.multilingual()
    db['lex'] = torch.as_tensor(db['offset'], device='cuda', dtype=torch.float32)
    model.requires_grad_(False)
    layers = [model.backbone.layers[-1].mlp.Wo, model.head.lift]
    weights = [torch.zeros_like(layer.weight, dtype=torch.float32, requires_grad=True) for layer in layers]
    hooks = [layer.register_forward_hook(residual(w)) for layer, w in zip(layers, weights, strict=True)]
    try:
        data, info, zeros = trace(model, tok, db, fit['zero'], weights, old)
    finally:
        for hook in hooks:
            hook.remove()
    result = summary(data)
    np.save(out / 'transfer.npy', data, allow_pickle=False)
    print(result)
    return dict(**result, parent=S801, pilot=info, keys=KEYS, zeros=zeros,
                scores=digest(out / 'transfer.npy'), updates=0,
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
