"""L1.1d/e: single-GPU training on FIT rows only, with paired seeds."""

import argparse
from copy import deepcopy
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from torch.nn import functional as F

from l1_encode import bind, check, digest, write_json
from l11_metrics import Panel, SEEDS
from l11_models import (DK, Impact, MODES, QK, TopK, WIDTH, objective,
                        prepare_impact, standardize)

STEPS, WARM, BATCH = 96, 160, 64


def fit_data(panel, device):
    iq, ix = panel.ids('fit'), panel.ids('fit', docs=True)
    mask = panel.gold[iq][:, ix]
    check(np.array_equal(mask.sum(1), panel.gold[iq].sum(1)), 'missing FIT positive')
    check((mask.sum(1) > 0).all() and (~mask).any(1).all(), 'bad targets')

    def dense(name):
        q, d = panel.vectors(name)
        return torch.tensor(q[iq], device=device), torch.tensor(d[ix], device=device)

    q, d = dense('9B')
    oldq, oldd = dense('pplx')
    teachers = dict(wemm=standardize(q @ d.T), pplx=standardize(oldq @ oldd.T))
    sq, sd = panel.vectors('slideon')
    inputs = prepare_impact(sq[iq], sd[ix], device)
    return q, d, torch.tensor(mask, device=device), teachers, inputs


def update(opt, net, loss):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    if isinstance(net, TopK):
        with torch.no_grad():
            net.atoms.copy_(F.normalize(net.atoms))


def save(path, net):
    tmp = path.with_suffix('.tmp')
    torch.save(net.state_dict(), tmp)
    tmp.replace(path)


def train(out, seed, data, log):
    q, d, mask, teachers, inputs = data
    torch.manual_seed(seed)
    start = time.monotonic()
    out.mkdir()
    bank = torch.cat((q, d))
    warm = TopK(bank.mean(0))
    save(out / 'random.pt', warm)
    opt = torch.optim.AdamW(warm.parameters(), lr=.0003, weight_decay=0., fused=True)
    for i in range(WARM):
        batch = bank[torch.randint(len(bank), (256,), device=q.device)]
        k = max(DK, 384 - i * 3)
        with torch.autocast('cuda', torch.bfloat16):
            loss = warm.reconstruction(batch, k)
        update(opt, warm, loss)
        if i % 20 == 0 or i == WARM - 1:
            log(seed, 'recon', i, loss)
    save(out / 'recon.pt', warm)
    del opt
    initial = Impact().to(q.device)
    rng = torch.Generator(device=q.device).manual_seed(seed)
    batches = [torch.randperm(len(q), generator=rng, device=q.device).split(BATCH)
               for _ in range((STEPS * BATCH + len(q) - 1) // len(q))]
    batches = [b for epoch in batches for b in epoch][:STEPS]
    features, raw, block = inputs
    for kind, model, lr in [('sae', warm, .00006), ('impact', initial, .01)]:
        for mode in MODES:
            net = deepcopy(model)
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=.001, fused=True)
            teacher = teachers['pplx' if mode == 'pplx' else 'wemm']
            for i, ids in enumerate(batches):
                if kind == 'sae':
                    with torch.autocast('cuda', torch.bfloat16):
                        values = net(q[ids], QK) @ net(d, DK).T
                else:
                    weight = net(features[ids]) * raw[ids]
                    values = torch.bmm(weight.unsqueeze(1), block[ids].float()).squeeze(1)
                loss = objective(standardize(values.float()), teacher[ids], mask[ids], mode)
                update(opt, net, loss)
                if i % 24 == 0 or i == STEPS - 1:
                    log(seed, kind + '-' + mode, i, loss)
            save(out / f'{kind}-{mode}.pt', net)
            del opt, net
    write_json(out / 'done.json', dict(seed=seed, seconds=time.monotonic() - start,
                                       peak_mib=torch.cuda.max_memory_allocated() / 2**20))


def main(root, track):
    check(os.environ.get('CUDA_VISIBLE_DEVICES') == '0', 'Explicit GPU0 binding required')
    usage = subprocess.check_output([
        'nvidia-smi', '-i', '0', '--query-gpu=memory.used,utilization.gpu',
        '--format=csv,noheader,nounits',
    ], text=True)
    used, util = map(int, usage.strip().split(','))
    check(used < 256 and util < 6, 'GPU busy')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    panel = Panel('panel')
    setup = dict(panel=digest(panel.path), seeds=list(SEEDS), width=WIDTH,
                 warm=WARM, steps=STEPS, batch=BATCH, qk=QK, dk=DK,
                 scripts={f.name: digest(f) for f in Path(__file__).parent.glob('l11_*.py')
                          if f.stem in {'l11_train', 'l11_models', 'l11_metrics', 'l11_encode'}})
    root.mkdir(exist_ok=True)
    bind(root / 'config.json', setup)
    task = None
    if track:
        from clearml import Task
        Task.set_offline(True)
        task = Task.init(project_name='LibEvoke/L1', task_name='L1.1 text FIT',
                         auto_connect_frameworks=False, auto_connect_arg_parser=False,
                         auto_resource_monitoring=False, reuse_last_task_id=False)
        task.connect(setup.copy())

    def log(seed, name, step, value):
        number = value.item()
        print(seed, name, step, number, time.time(), flush=True)
        if task:
            task.get_logger().report_scalar(name, str(seed), number, iteration=step)

    try:
        data = fit_data(panel, 'cuda')
        for seed in SEEDS:
            out = root / str(seed)
            if not (out / 'done.json').exists():
                train(out, seed, data, log)
        write_json(root / 'done.json', dict(checkpoints={
            str(f.relative_to(root)): digest(f) for f in root.glob('*/*.pt')}))
    except Exception:
        if task:
            task.mark_failed()
        raise
    finally:
        if task:
            task.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('train'))
    parser.add_argument('--clearml', action='store_true')
    args = parser.parse_args()
    main(args.out, args.clearml)
