"""Post-hoc capacity check: same FIT data, same features, nonlinear readout."""

from contextlib import chdir
from pathlib import Path

import numpy as np
import torch
from torch import nn

from l1_encode import bind, check, digest
from l13_eval import compare
from l13_scores import SEEDS, order, unchanged
from l15_scale import rms, verify_trace
from l15_slates import OUT, receipt
from l16_eval import quality
from l18_review import decompose
from l18_ridge import GAP, center, columns, standard
from l18_train import STATES, config, load


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32)


def feature(data, scale):
    return tensor((center(columns(data, 'XL')) / scale).clip(-5., 5.))


def objective(mask, target):
    n = mask.sum(1, keepdims=True)
    w = (mask / np.maximum(n, 1)) * (n >= 2)
    y = target - (w * target).sum(1, keepdims=True)
    w = w / w.sum() * len(mask)
    return tensor(w), tensor(y / np.sqrt((w * y ** 2).sum() / len(mask)))


def cost(pred, w, y):
    mean = (w * pred).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp(min=1.e-8)
    return ((pred - mean - y).square() * w).sum(1).mean()


def network(width):
    return nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, 32),
                         nn.SiLU(), nn.Linear(32, 1))


@torch.inference_mode()
def predict(model, x):
    return center(model(x).squeeze(-1).numpy().astype('d'))


def fit(x, targets, kind, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = network(x.shape[-1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    trace = []
    for _ in range(8):
        steps = []
        for ix in torch.as_tensor(rng.permutation(len(x))).split(64):
            p = model(x[ix]).squeeze(-1)
            loss = sum(cost(p, targets[k][0][ix], targets[k][1][ix]) for k in kind) / len(kind)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            steps.append(loss.item())
        trace.append(float(np.mean(steps)))
    check(np.isfinite(trace).all(), 'Training loss')
    return model.eval(), trace


def train():
    from clearml import Task

    ds, data, t = load('fit')
    with np.load(STATES / 'L-H.npz') as z:
        scale = z['scale']
    x = feature(data, scale)
    targets = dict(H=objective(ds['judged'], ds['gains']),
                   T=objective(np.ones_like(ds['judged']), standard(t)))
    cfg = dict(code=digest(Path(__file__)), lock=digest(OUT / 'lock.json'),
               epochs=8, lr=.002, hidden=[64, 32], batch=64, seeds=list(SEEDS))
    bind(OUT / 'capacity-config.json', cfg)
    Task.set_offline(True)
    task = Task.init(project_name='LibEvoke/L1', task_name='L1.8 Nonlinear control',
                     auto_connect_frameworks={'detect_repository': False, 'pytorch': False,
                                              'matplotlib': False},
                     auto_connect_arg_parser=False, auto_resource_monitoring=False,
                     reuse_last_task_id=False)
    states, losses, factors = {}, {}, {}
    try:
        task.connect(cfg.copy())
        for kind in ('H', 'T', 'HT'):
            for seed in SEEDS:
                key = f'M{kind}-{seed}'
                path = STATES / (key + '.pt')
                check(not path.exists(), 'Existing model')
                model, trace = fit(x, targets, kind, seed)
                torch.save(model.state_dict(), path)
                states[key], losses[key] = digest(path), trace
                factors[key] = GAP / rms(predict(model, x))
                for i, loss in enumerate(trace):
                    task.get_logger().report_scalar('M' + kind, str(seed), loss, iteration=i)
        bind(OUT / 'capacity-lock.json', dict(config=cfg, states=states, factors=factors,
                                             losses=losses))
    finally:
        task.close()


def replay(name, lock):
    ds, data, t = load(name)
    with np.load(STATES / 'L-H.npz') as z:
        x = feature(data, z['scale'])
    base = quality(ds, unchanged(ds))
    b = ds['start'].astype('d')
    target = standard(t)
    values, rows = {}, {}
    for kind in ('H', 'T', 'HT'):
        scores, fidelity, residual = [], [], []
        for seed in SEEDS:
            key = f'M{kind}-{seed}'
            path = STATES / (key + '.pt')
            check(digest(path) == lock['states'][key], key)
            model = network(x.shape[-1])
            model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
            pred = predict(model.eval(), x)
            r = order(b + pred * lock['factors'][key], ds['ids'])
            scores.append(quality(ds, r))
            if kind == 'T':
                fidelity.append(float(1. - np.mean((target - pred) ** 2)))
                residual.append(decompose(ds, target, pred, base)['residual']['mean'])
        values[kind] = np.mean(scores, axis=0)
        rows[kind] = dict(delta=compare(ds, values[kind], base), fidelity=fidelity,
                          residual=residual, seeds=[float((v - base)[ds['ideal'] > 0, 0].mean())
                                                    for v in scores])
    rows['contrast'] = compare(ds, values['HT'], values['H'])
    return rows


if __name__ == '__main__':
    torch.set_num_threads(1)
    check(receipt('lock')['config'] == config(), 'Source drift')
    check(digest(STATES / 'L-H.npz') == receipt('lock')['states']['L-H'], 'Input scaling')
    check(not (OUT / 'capacity.json').exists(), 'Already reviewed')
    if not (OUT / 'capacity-lock.json').exists():
        train()
    lock = receipt('capacity-lock')
    check(lock['config']['code'] == digest(Path(__file__)) and
          lock['config']['lock'] == digest(OUT / 'lock.json'), 'Capacity lock')
    with chdir('extra'):
        trace = verify_trace(lock)
    panels = {k: replay(k, lock) for k in ('eval', 'wands', 'trec')}
    bind(OUT / 'capacity.json', dict(panels=panels, trace=trace,
                                     lock=digest(OUT / 'capacity-lock.json')))
    for k, v in panels.items():
        print(k, v['contrast'], v['T']['fidelity'])
