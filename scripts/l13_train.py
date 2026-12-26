"""Train gain-sensitive scorers and out-of-fold decision models."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from l1_encode import bind, check, digest, write_json
from l12_witness import idle
from l13_data import OUT
from l13_scores import D, SEEDS, metrics, order, query_features, read, unchanged

STATES = Path('states')
BATCH = 128


def net(width, gate):
    layer = nn.Sequential(nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, 2 if gate else 1))
    nn.init.zeros_(layer[-1].weight)
    nn.init.constant_(layer[-1].bias, -3. if gate else 0.)
    return layer


def pair_weights(y, ideal):
    # Each pair is counted once, with the higher grade on the positive side.
    diff = np.maximum(y[:, :, None] - y[:, None, :], 0.)
    return diff * abs(D[:, None] - D) / np.maximum(ideal[:, None, None], 1.e-10)


def preferences(model, inputs, base):
    return base + 1.5 * torch.tanh(model(inputs).squeeze(-1))


def gate_targets(gain):
    return np.stack([gain.clip(min=0.), (-gain).clip(min=0.)], axis=1)


def optimize(x, y, seed, start=None):
    gate = start is None
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = net(x.shape[-1], gate).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    features = torch.as_tensor(x, device='cuda', dtype=torch.float32)
    target = torch.as_tensor(y, device='cuda', dtype=torch.float32)
    if not gate:
        base = torch.as_tensor(start, device='cuda', dtype=torch.float32)
    trace = []
    for _ in range(10 if gate else 6):
        indices = rng.permutation(len(x))
        losses = []
        for a in range(0, len(x), BATCH):
            ix = torch.as_tensor(indices[a:a + BATCH], device='cuda')
            if gate:
                loss = F.binary_cross_entropy_with_logits(model(features[ix]), target[ix])
            else:
                score = preferences(model, features[ix], base[ix])
                loss = (F.softplus(score[:, None, :] - score[:, :, None])
                        * target[ix]).sum((1, 2)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        trace.append(torch.stack(losses).mean().item())
    check(np.isfinite(trace).all(), 'Nonfinite training loss')
    return model.eval().cpu(), trace


@torch.inference_mode()
def propose(model, x, start, ids):
    new = preferences(model, torch.from_numpy(x), torch.from_numpy(start)).numpy()
    ranking = order(new, ids)
    return ranking, query_features(x, start, ids, new, ranking)


def train_seed(ds, seed, task):
    valid = ds['ideal'] > 0
    weights = pair_weights(ds['gains'], ds['ideal'])
    valid_ids = ds['ids'] >= 0
    weights *= valid_ids[:, None, :] & valid_ids[:, :, None]
    seen = np.zeros(len(valid), int)
    oof = np.empty_like(ds['ids'])
    losses = {}

    for k in range(4):
        test = ds['folds'] == k
        fit = ~test & valid
        check(set(ds['keys'][fit]).isdisjoint(ds['keys'][test]), 'Leaked query group')
        model, losses[f'fold{k}'] = optimize(ds['x'][fit], weights[fit], seed,
                                            ds['start'][fit])
        rank, f = propose(model, ds['x'][test], ds['start'][test], ds['ids'][test])
        if k == 0:
            features = np.empty((len(valid), f.shape[1]), dtype='f')
        oof[test], features[test] = rank, f
        seen[test] += 1
    check((seen == 1).all(), 'OOF coverage')
    gain = (metrics(ds, oof) - metrics(ds, unchanged(ds)))[:, 0]
    np.savez(OUT / f'oof-{seed}.npz', gain=gain, seen=seen, fold=ds['folds'],
             keys=ds['keys'], ranking=oof)
    mu = features[valid].mean(0)
    sigma = np.maximum(features[valid].std(0), 1.e-4)
    gate, losses['gate'] = optimize(((features[valid] - mu) / sigma).clip(-5, 5),
                                    gate_targets(gain[valid]), seed)
    model, losses['full'] = optimize(ds['x'][valid], weights[valid], seed, ds['start'][valid])
    path = STATES / f'{seed}.pt'
    torch.save(dict(scorer=model.state_dict(), gate=gate.state_dict(),
                    mu=torch.from_numpy(mu), sigma=torch.from_numpy(sigma)), path)
    if task:
        for key, trace in losses.items():
            for epoch, value in enumerate(trace):
                task.get_logger().report_scalar(key, str(seed), value, iteration=epoch)
    print('seed', seed, 'OOF', gain[valid].mean(), 'full', losses['full'][-1])
    return dict(sha=digest(path), losses=losses, oof=float(gain[valid].mean()),
                helped=int((gain > 1.e-9).sum()), hurt=int((gain < -1.e-9).sum()))


def versions():
    root = Path(__file__).parent
    return {name: digest(root / name) for name in [
        'l13_scores.py', 'l13_train.py', 'l13_eval.py', 'l13_data.py', 'l1-3-select.md']}


def main(track):
    idle()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    check(not (OUT / 'train.json').exists(), 'Already trained')
    data = read('fit')
    config = dict(files=versions(), seeds=list(SEEDS), fit=digest(Path('data/fit.npz')),
                  batch=BATCH, epochs=[6, 10])
    bind(OUT / 'config.json', config)
    task = None
    if track:
        from clearml import Task
        Task.set_offline(True)
        task = Task.init(project_name='LibEvoke/L1', task_name='L1.3 ESCI OOF',
                         auto_connect_frameworks=False, auto_connect_arg_parser=False,
                         auto_resource_monitoring=False, reuse_last_task_id=False)
        task.connect(config.copy())
    try:
        then = time.monotonic()
        runs = {str(seed): train_seed(data, seed, task) for seed in SEEDS}
        write_json(OUT / 'train.json', dict(seeds=runs, seconds=time.monotonic() - then,
                                            peak_mib=torch.cuda.max_memory_allocated() / 2**20))
    except Exception:
        if task:
            task.mark_failed()
        raise
    finally:
        if task:
            task.close()


def load(seed):
    info = json.loads((OUT / 'train.json').read_text())
    path = STATES / f'{seed}.pt'
    check(digest(path) == info['seeds'][str(seed)]['sha'], 'Bad state')
    state = torch.load(path, weights_only=True, map_location='cpu')
    scorer, gate = net(12, False), net(len(state['mu']), True)
    scorer.load_state_dict(state['scorer'])
    gate.load_state_dict(state['gate'])
    return scorer.eval(), gate.eval(), state['mu'], state['sigma']


@torch.inference_mode()
def infer(models, x, start, ids):
    scorer, gate, mu, sigma = models
    ranking, f = propose(scorer, x, start, ids)
    predictions = gate(((torch.from_numpy(f) - mu) / sigma).clamp(-5, 5)).sigmoid()
    return ranking, predictions.numpy()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--clearml', action='store_true')
    main(parser.parse_args().clearml)
